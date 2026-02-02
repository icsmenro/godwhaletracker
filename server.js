require('dotenv').config();
const express = require('express');
const rateLimit = require('express-rate-limit');
const { ethers } = require('ethers');
const axios = require('axios');
const _ = require('lodash');
const NodeCache = require('node-cache');
const winston = require('winston');
const z = require('zod');
const tf = require('@tensorflow/tfjs');  // Pure JS version – Vercel compatible

const logger = winston.createLogger({
  level: 'info',
  format: winston.format.combine(
    winston.format.timestamp(),
    winston.format.printf(({ timestamp, level, message }) => `${timestamp} [${level.toUpperCase()}]: ${message}`)
  ),
  transports: [new winston.transports.Console()]
});

const app = express();
app.set('trust proxy', 1);
app.use(express.json());

app.use(rateLimit({
  windowMs: 60 * 1000,
  max: 40,
  message: { error: 'Too many requests, please try again later.' }
}));

const cache = new NodeCache({ stdTTL: 900 }); // 15 min TTL

const AXIOS_TIMEOUT = 10000;

// Providers
const ethProvider = new ethers.JsonRpcProvider('https://eth.public-rpc.com');
const baseProvider = new ethers.JsonRpcProvider('https://mainnet.base.org');

// ERC20 ABI – just decimals
const ERC20_ABI = [
  'function decimals() view returns (uint8)'
];

// Known wallet labels
let KNOWN_LABELS = {};
async function loadPublicLabels() {
  const cacheKey = 'public_labels';
  let labels = cache.get(cacheKey);
  if (labels) return labels;

  const url = 'https://raw.githubusercontent.com/function03-labs/WalletLabels/main/data/ethereum.json';
  try {
    const res = await axios.get(url, { timeout: AXIOS_TIMEOUT });
    labels = {};
    res.data.forEach(item => {
      labels[item.address.toLowerCase()] = { label: item.name, type: item.type || 'unknown' };
    });
    KNOWN_LABELS = labels;
    cache.set(cacheKey, labels, 86400); // 24h
  } catch (err) {
    logger.error('Failed to load public labels', { error: err.message });
  }
  return labels || {};
}
loadPublicLabels();

const TRANSFER_TOPIC = '0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef';

let model = null;

async function trainMLModel() {
  if (model) return;

  try {
    model = tf.sequential();
    model.add(tf.layers.dense({ units: 64, activation: 'relu', inputShape: [5] }));
    model.add(tf.layers.dense({ units: 32, activation: 'relu' }));
    model.add(tf.layers.dense({ units: 1, activation: 'sigmoid' }));

    model.compile({ optimizer: 'adam', loss: 'binaryCrossentropy' });

    // Small synthetic dataset – fast even on CPU
    const xsData = [];
    const ysData = [];
    for (let i = 0; i < 50; i++) {
      xsData.push([
        Math.random(),
        Math.random(),
        Math.floor(Math.random() * 50),
        Math.random(),
        Math.random()
      ]);
      ysData.push([(xsData[i][0] > 0.5 && xsData[i][1] > 0.4 && xsData[i][2] > 10) ? 1 : 0]);
    }

    const xs = tf.tensor2d(xsData);
    const ys = tf.tensor2d(ysData);

    logger.info('Training lightweight ML model (pure JS backend)...');
    await model.fit(xs, ys, { epochs: 200, verbose: 0 });
    logger.info('ML model trained!');

    xs.dispose();
    ys.dispose();
  } catch (err) {
    logger.error('ML training failed', { error: err.message });
  }
}
trainMLModel();

async function predictAccumulation(features) {
  if (!model) return 50;
  try {
    const input = tf.tensor2d([features]);
    const pred = model.predict(input);
    const score = Math.round((await pred.data())[0] * 100);
    input.dispose();
    pred.dispose();
    return score;
  } catch (err) {
    logger.error('Prediction failed', { error: err.message });
    return 50;
  }
}

const TOOLS = [
  {
    name: 'get_top_accumulating_tokens',
    title: 'Top Whale Accumulating Tokens',
    description: 'Multi-source ranked tokens with whale inflows, ML score, anomalies (Etherscan + Covalent + Dune + TheGraph)',
    price: 0.20,
    inputSchema: {
      type: 'object',
      properties: {
        timeframe: { type: 'string', enum: ['24h', '7d', '30d'], default: '7d' },
        chain: { type: 'string', enum: ['ethereum', 'base'], default: 'ethereum' },
        min_usd: { type: 'number', default: 1000000 }
      }
    }
  },
  {
    name: 'get_whale_accumulation',
    title: 'Token Whale Analysis',
    description: 'Detailed inflows, outflows, whale count, P&L estimate, persona clusters for token',
    price: 0.20,
    inputSchema: {
      type: 'object',
      properties: {
        contract_address: { type: 'string' },
        timeframe: { type: 'string', default: '7d' },
        chain: { type: 'string', default: 'ethereum' }
      },
      required: ['contract_address']
    }
  },
  {
    name: 'analyze_large_transfer',
    title: 'Transfer Analysis',
    description: 'Context, intent, labels, anomaly flags for tx hash',
    price: 0.15,
    inputSchema: {
      type: 'object',
      properties: {
        tx_hash: { type: 'string' },
        chain: { type: 'string', default: 'ethereum' }
      },
      required: ['tx_hash']
    }
  },
  {
    name: 'profile_wallet',
    title: 'Wallet Profiler',
    description: 'P&L, holdings, persona (whale/sniper), activity summary, smart score',
    price: 0.25,
    inputSchema: {
      type: 'object',
      properties: {
        wallet_address: { type: 'string' },
        chain: { type: 'string', default: 'ethereum' }
      },
      required: ['wallet_address']
    }
  }
];

let ctxMiddleware = null;

async function loadCtxMiddleware() {
  if (ctxMiddleware) return ctxMiddleware;
  try {
    const { createContextMiddleware } = await import('@ctxprotocol/sdk');
    ctxMiddleware = createContextMiddleware();
    logger.info('CTX Protocol middleware loaded');
    return ctxMiddleware;
  } catch (err) {
    logger.error('Failed to load @ctxprotocol/sdk', { error: err.message });
    return null;
  }
}

async function getTopTokens(chain = 'ethereum', limit = 40) {
  const cacheKey = `top_tokens_${chain}`;
  let tokens = cache.get(cacheKey);
  if (tokens) return tokens;

  try {
    const url = 'https://api.coingecko.com/api/v3/coins/markets?vs_currency=usd&order=volume_desc&per_page=100&page=1';
    const res = await axios.get(url, { timeout: AXIOS_TIMEOUT });
    tokens = res.data
      .filter(t => chain === 'base' ? t.platforms?.base : t.platforms?.ethereum)
      .slice(0, limit)
      .map(t => ({
        contract: chain === 'base' ? t.platforms?.base : t.platforms?.ethereum,
        symbol: t.symbol?.toUpperCase() || 'UNKNOWN',
        price: t.current_price || 1,
        id: t.id
      }))
      .filter(t => t.contract);

    cache.set(cacheKey, tokens, 3600);
    return tokens;
  } catch (err) {
    logger.error('Failed to fetch top tokens', { error: err.message });
    return [];
  }
}

async function getTokenDecimals(provider, contractAddress) {
  const contract = new ethers.Contract(contractAddress, ERC20_ABI, provider);
  try {
    return await contract.decimals();
  } catch {
    return 18;
  }
}

async function fetchFromCovalent(chainId, fromBlock, tokenAddress = null) {
  try {
    let url = `https://api.covalenthq.com/v1/${chainId}/block_v2/latest/?key=${process.env.COVALENT_API_KEY}`;
    if (tokenAddress) {
      url = `https://api.covalenthq.com/v1/${chainId}/events/address/${tokenAddress}/?starting-block=${fromBlock}&ending-block=latest&key=${process.env.COVALENT_API_KEY}`;
    }
    const res = await axios.get(url, { timeout: AXIOS_TIMEOUT });
    return res.data?.data?.items || [];
  } catch (err) {
    logger.error('Covalent fetch failed', { error: err.message });
    return [];
  }
}

async function fetchFromDune(queryId) {
  try {
    const url = `https://api.dune.com/api/v1/query/${queryId}/results?api_key=${process.env.DUNE_API_KEY}`;
    const res = await axios.get(url, { timeout: AXIOS_TIMEOUT });
    return res.data?.rows || [];
  } catch (err) {
    logger.error('Dune fetch failed', { error: err.message });
    return [];
  }
}

async function fetchFromTheGraph(subgraph, query) {
  try {
    const url = 'https://api.thegraph.com/subgraphs/name/uniswap/uniswap-v3';
    const res = await axios.post(url, { query }, { timeout: AXIOS_TIMEOUT });
    return res.data?.data || {};
  } catch (err) {
    logger.error('TheGraph fetch failed', { error: err.message });
    return {};
  }
}

async function fetchLargeTransfers(params) {
  const { chain = 'ethereum', timeframe = '7d', minUsd = 1000000, token_address = null } = params;
  const chainId = chain === 'base' ? 8453 : 1;
  const provider = chain === 'base' ? baseProvider : ethProvider;

  let latestBlock;
  try {
    latestBlock = await provider.getBlockNumber();
  } catch (err) {
    logger.error('Failed to get latest block', { error: err.message });
    return [];
  }

  const blocksBack = timeframe === '24h' ? 7200 : timeframe === '7d' ? 50400 : 216000;
  const fromBlock = latestBlock - blocksBack;

  let transfers = [];

  let tokens = token_address
    ? [{ contract: token_address, symbol: 'UNKNOWN', price: 1, id: 'unknown' }]
    : await getTopTokens(chain);

  const baseUrl = chain === 'base' ? 'https://api.basescan.org/api' : 'https://api.etherscan.io/api';
  const apiKey = chain === 'base' ? process.env.BASESCAN_API_KEY : process.env.ETHERSCAN_API_KEY;

  await Promise.all(tokens.map(async (token) => {
    const decimals = await getTokenDecimals(provider, token.contract);
    let page = 1;
    while (page <= 5) {
      const url = `${baseUrl}?module=logs&action=getLogs&fromBlock=${fromBlock}&toBlock=latest&address=${token.contract}&topic0=${TRANSFER_TOPIC}&page=${page}&offset=1000&apikey=${apiKey}`;
      let res;
      try {
        res = await axios.get(url, { timeout: AXIOS_TIMEOUT });
      } catch {
        res = { data: { result: [] } };
      }

      if (!res.data?.result?.length) break;

      res.data.result.forEach(log => {
        let value;
        try {
          value = ethers.getBigInt(log.data);
        } catch {
          return;
        }
        const amount = parseFloat(ethers.formatUnits(value, decimals));
        const usdValue = amount * (token.price || 1);
        if (usdValue < minUsd) return;

        const from = '0x' + log.topics[1].slice(-40).toLowerCase();
        const to   = '0x' + log.topics[2].slice(-40).toLowerCase();

        const labelFrom = KNOWN_LABELS[from] || { label: 'unknown', type: 'unknown' };
        const labelTo   = KNOWN_LABELS[to]   || { label: 'unknown', type: 'unknown' };

        transfers.push({
          token: token.symbol,
          usdValue,
          from,
          to,
          labelFrom: labelFrom.label,
          typeFrom: labelFrom.type,
          labelTo: labelTo.label,
          typeTo: labelTo.type,
          txHash: log.transactionHash,
          anomaly: usdValue > minUsd * 5 || labelFrom.type === 'exchange'
        });
      });

      page++;
    }
  }));

  // Covalent
  const covalentData = await fetchFromCovalent(chainId, fromBlock, token_address);
  covalentData.forEach(item => {
    if (item.decoded?.name === 'Transfer' && !transfers.some(t => t.txHash === item.tx_hash)) {
      const valueStr = item.decoded.params?.find(p => p.name === 'value')?.value || '0';
      const usdValue = (Number(valueStr) / 1e18) * (tokens[0]?.price || 1);
      if (usdValue < minUsd) return;

      transfers.push({
        token: 'UNKNOWN',
        usdValue,
        from: item.sender_address?.toLowerCase(),
        to: item.decoded.params?.find(p => p.name === 'to')?.value?.toLowerCase(),
        labelFrom: 'covalent',
        txHash: item.tx_hash,
        anomaly: false
      });
    }
  });

  // Dune
  const duneQueryId = '2388375'; // Replace if outdated
  const duneData = await fetchFromDune(duneQueryId);
  duneData.forEach(row => {
    if (row.amount_usd >= minUsd && (!token_address || row.token_address === token_address)) {
      transfers.push({
        token: row.token_symbol || 'ETH',
        usdValue: row.amount_usd,
        from: row.from_address?.toLowerCase(),
        to: row.to_address?.toLowerCase(),
        labelFrom: 'dune',
        txHash: row.tx_hash,
        anomaly: row.amount_usd > minUsd * 10
      });
    }
  });

  // TheGraph (Uniswap V3)
  const timestampGt = Math.floor(Date.now() / 1000 - blocksBack * 13);
  const graphQuery = `{
    swaps(
      first: 100,
      orderBy: amountUSD,
      orderDirection: desc,
      where: { timestamp_gt: ${timestampGt}, amountUSD_gt: ${minUsd} }
    ) {
      token0 { symbol address }
      token1 { symbol address }
      amountUSD
      origin
      transaction { id }
    }
  }`;

  const graphData = await fetchFromTheGraph('uniswap-v3', graphQuery);
  graphData.swaps?.forEach(swap => {
    if (token_address &&
        swap.token0.address.toLowerCase() !== token_address.toLowerCase() &&
        swap.token1.address.toLowerCase() !== token_address.toLowerCase()) {
      return;
    }

    transfers.push({
      token: swap.token0.symbol || swap.token1.symbol || 'UNKNOWN',
      usdValue: parseFloat(swap.amountUSD || 0),
      from: swap.origin?.toLowerCase(),
      to: 'DEX',
      labelFrom: 'thegraph',
      txHash: swap.transaction?.id || 'unknown',
      anomaly: parseFloat(swap.amountUSD || 0) > minUsd * 5
    });
  });

  return _.uniqBy(transfers, 'txHash')
    .filter(t => t.usdValue && !isNaN(t.usdValue));
}

async function getPriceHistory(tokenId, timeframe) {
  const days = timeframe === '24h' ? 1 : timeframe === '7d' ? 7 : 30;
  try {
    const url = `https://api.coingecko.com/api/v3/coins/${tokenId}/market_chart?vs_currency=usd&days=${days}`;
    const res = await axios.get(url, { timeout: AXIOS_TIMEOUT });
    return res.data?.prices || [];
  } catch {
    return [];
  }
}

app.get('/', (req, res) => {
  res.json({
    status: 'online',
    service: 'GodWhaleTracker MCP - Pure JS / Vercel Edition',
    endpoint: 'POST /mcp',
    methods: ['initialize', 'tools/list', 'tools/call'],
    time: new Date().toISOString()
  });
});

app.post('/mcp', async (req, res) => {
  const rpcReq = req.body || {};
  const id = rpcReq.id ?? null;

  if (rpcReq.jsonrpc !== '2.0') {
    return res.status(400).json({ jsonrpc: '2.0', id, error: { code: -32600, message: 'Invalid Request' } });
  }

  const method = rpcReq.method;

  if (method === 'initialize') {
    return res.json({
      jsonrpc: '2.0',
      id,
      result: {
        protocolVersion: rpcReq.params?.protocolVersion || '1',
        capabilities: { tools: {}, resources: {}, prompts: {} },
        serverInfo: { name: 'GodWhaleTracker', version: '2.0 - Pure JS' }
      }
    });
  }

  if (method === 'tools/list') {
    return res.json({ jsonrpc: '2.0', id, result: { tools: TOOLS } });
  }

  if (method === 'resources/list' || method === 'prompts/list') {
    return res.json({ jsonrpc: '2.0', id, result: { [method.split('/')[0]]: [] } });
  }

  const middleware = await loadCtxMiddleware();
  if (!middleware) {
    return res.json({ jsonrpc: '2.0', id, error: { code: -32002, message: 'Auth unavailable' } });
  }

  middleware(req, res, async (err) => {
    if (err) {
      logger.warn('Auth failed', { error: err?.message });
      return res.json({ jsonrpc: '2.0', id, error: { code: -32001, message: 'Unauthorized' } });
    }

    try {
      if (method === 'tools/call') {
        const params = rpcReq.params || {};
        const toolName = params.name || params.tool;
        const args = params.arguments || params.input || {};

        let result;

        if (toolName === 'get_top_accumulating_tokens') {
          const schema = z.object({
            timeframe: z.string().optional(),
            chain: z.string().optional(),
            min_usd: z.number().optional()
          });
          const validated = schema.parse(args);
          const transfers = await fetchLargeTransfers(validated);

          const tokenMap = _.groupBy(transfers, 'token');
          result = await Promise.all(Object.entries(tokenMap).map(async ([token, txs]) => {
            const inflows = txs.reduce((s, t) => s + (t.typeFrom === 'exchange' || t.anomaly ? t.usdValue : 0), 0);
            const outflows = txs.reduce((s, t) => s + (t.typeTo === 'exchange' ? t.usdValue : 0), 0);
            const total = txs.reduce((s, t) => s + t.usdValue, 0);
            const netRatio = inflows / (total + 1);
            const cexRatio = txs.filter(t => t.typeFrom === 'exchange').length / (txs.length || 1);
            const uniqueWhales = new Set(txs.map(t => t.to)).size;
            const normVolume = Math.min(inflows / 50000000, 1);
            const anomalyFactor = txs.filter(t => t.anomaly).length / (txs.length || 1);

            const features = [netRatio, cexRatio, uniqueWhales, normVolume, anomalyFactor];
            const score = await predictAccumulation(features);

            return {
              token,
              net_inflow_usd: inflows - outflows,
              unique_whales: uniqueWhales,
              accumulation_score: score,
              confidence: score > 80 ? 95 : 70,
              anomalies: txs.filter(t => t.anomaly).length,
              top_labels: _.countBy(txs, 'labelTo'),
              sources: _.uniq(txs.map(t => t.labelFrom))
            };
          }));

          result = result
            .filter(t => t.net_inflow_usd > 0)
            .sort((a, b) => b.accumulation_score - a.accumulation_score)
            .slice(0, 10);
        }
        else if (toolName === 'get_whale_accumulation') {
          const schema = z.object({
            contract_address: z.string(),
            timeframe: z.string().optional(),
            chain: z.string().optional()
          });
          const validated = schema.parse(args);
          const transfers = await fetchLargeTransfers({ ...validated, token_address: validated.contract_address });

          const inflows = transfers.reduce((s, t) => s + (t.typeFrom === 'exchange' ? t.usdValue : 0), 0);
          const outflows = transfers.reduce((s, t) => s + (t.typeTo === 'exchange' ? t.usdValue : 0), 0);
          const uniqueWhales = new Set(transfers.map(t => t.to)).size;
          const netRatio = inflows / (inflows + outflows + 1);
          const cexRatio = transfers.filter(t => t.typeFrom === 'exchange').length / (transfers.length || 1);
          const normVolume = Math.min(inflows / 50000000, 1);
          const anomalyFactor = transfers.filter(t => t.anomaly).length / (transfers.length || 1);
          const features = [netRatio, cexRatio, uniqueWhales, normVolume, anomalyFactor];
          const score = await predictAccumulation(features);

          const token = (await getTopTokens(validated.chain, 1)).find(t => t.contract === validated.contract_address) || { id: 'ethereum' };
          const prices = await getPriceHistory(token.id, validated.timeframe);
          const avgPriceChange = prices.length > 1 ? (prices[prices.length - 1][1] - prices[0][1]) / prices[0][1] : 0;
          const pnlEstimate = avgPriceChange * inflows;

          const personas = uniqueWhales > 20 ? 'whale pod' : uniqueWhales > 5 ? 'smart money group' : 'solo sniper';

          result = {
            net_inflow_usd: inflows - outflows,
            whale_count: uniqueWhales,
            accumulation_score: score,
            pnl_estimate: pnlEstimate,
            personas,
            anomalies: transfers.filter(t => t.anomaly).length,
            top_transfers: transfers.slice(0, 5).map(t => ({ txHash: t.txHash, usdValue: t.usdValue }))
          };
        }
        else if (toolName === 'analyze_large_transfer') {
          const schema = z.object({
            tx_hash: z.string(),
            chain: z.string().optional()
          });
          const validated = schema.parse(args);
          const provider = validated.chain === 'base' ? baseProvider : ethProvider;

          const baseUrl = validated.chain === 'base' ? 'https://api.basescan.org/api' : 'https://api.etherscan.io/api';
          const apiKey = validated.chain === 'base' ? process.env.BASESCAN_API_KEY : process.env.ETHERSCAN_API_KEY;

          const url = `${baseUrl}?module=transaction&action=gettxreceiptstatus&txhash=${validated.tx_hash}&apikey=${apiKey}`;
          await axios.get(url, { timeout: AXIOS_TIMEOUT }).catch(() => ({}));

          let tx;
          try {
            tx = await provider.getTransaction(validated.tx_hash);
          } catch {
            tx = { from: '0x0', to: '0x0', value: 0n };
          }

          const fromLabel = KNOWN_LABELS[tx.from?.toLowerCase()] || { label: 'unknown' };
          const toLabel = KNOWN_LABELS[tx.to?.toLowerCase()] || { label: 'unknown' };

          const features = [0.5, fromLabel.type === 'exchange' ? 1 : 0, 1, Number(tx.value) / 1e18, 0.5];
          const score = await predictAccumulation(features);
          const direction = score > 50 ? 'accumulation' : 'distribution';

          const anomaly = Number(tx.value) > 1e21 || fromLabel.type === 'exchange'; // >1000 ETH approx

          const prices = await getPriceHistory('ethereum', '24h');
          const priceChange = prices.length > 1 ? ((prices[prices.length - 1][1] - prices[0][1]) / prices[0][1]) * 100 : 0;

          result = {
            direction,
            labels: { from: fromLabel.label, to: toLabel.label },
            anomaly,
            price_impact_pct: priceChange,
            tx_details: {
              value: ethers.formatEther(tx.value || 0n),
              from: tx.from,
              to: tx.to
            }
          };
        }
        else if (toolName === 'profile_wallet') {
          const schema = z.object({
            wallet_address: z.string(),
            chain: z.string().optional()
          });
          const validated = schema.parse(args);
          const chainId = validated.chain === 'base' ? 8453 : 1;

          let holdings = [];
          try {
            const url = `https://api.covalenthq.com/v1/${chainId}/address/${validated.wallet_address}/balances_v2/?key=${process.env.COVALENT_API_KEY}`;
            const res = await axios.get(url, { timeout: AXIOS_TIMEOUT });
            holdings = res.data?.data?.items?.map(item => ({
              token: item.contract_ticker_symbol || 'UNKNOWN',
              balance: Number(item.balance) / (10 ** (item.contract_decimals || 18))
            })) || [];
          } catch {}

          const baseUrl = validated.chain === 'base' ? 'https://api.basescan.org/api' : 'https://api.etherscan.io/api';
          const apiKey = validated.chain === 'base' ? process.env.BASESCAN_API_KEY : process.env.ETHERSCAN_API_KEY;
          const txUrl = `${baseUrl}?module=account&action=txlist&address=${validated.wallet_address}&sort=desc&apikey=${apiKey}`;
          let txRes;
          try {
            txRes = await axios.get(txUrl, { timeout: AXIOS_TIMEOUT });
          } catch {
            txRes = { data: { result: [] } };
          }
          const txs = txRes.data?.result?.slice(0, 50) || [];

          let pnl = 0;
          txs.forEach(tx => {
            const val = parseFloat(ethers.formatEther(tx.value || '0'));
            if (tx.from?.toLowerCase() === validated.wallet_address.toLowerCase()) {
              pnl -= val;
            } else {
              pnl += val;
            }
          });

          const activity = {
            tx_count: txs.length,
            last_tx: txs[0] ? new Date(Number(txs[0].timeStamp) * 1000).toISOString() : null,
            anomalies: txs.filter(tx => parseFloat(ethers.formatEther(tx.value || '0')) > 1000).length
          };

          const txFreq = txs.length / 7;
          const avgSize = txs.length ? pnl / txs.length : 0;
          const cexCount = txs.filter(tx => KNOWN_LABELS[tx.to?.toLowerCase()]?.type === 'exchange').length / (txs.length || 1);
          const features = [txFreq / 10, avgSize / 1000, cexCount, txs.length > 20 ? 1 : 0, activity.anomalies / (txs.length || 1)];
          const score = await predictAccumulation(features);

          const persona =
            score > 80 ? 'Smart Money Whale' :
            score > 50 ? 'Sniper Bot' :
            score > 30 ? 'VC Exit Farm' : 'Retail Bagholder';

          result = {
            holdings,
            pnl: Math.round(pnl * 100) / 100,
            persona,
            activity_summary: activity,
            smart_score: score
          };
        }
        else {
          throw new Error('Unknown tool');
        }

        return res.json({ jsonrpc: '2.0', id, result });
      }
    } catch (error) {
      logger.error('Tool execution error', { error: error.message, stack: error.stack });
      return res.json({ jsonrpc: '2.0', id, error: { code: -32603, message: error.message || 'Internal server error' } });
    }
  });
});

const PORT = process.env.PORT || 3000;
app.listen(PORT, () => {
  logger.info(`GodWhaleTracker MCP running on port ${PORT} (pure tfjs backend – Vercel compatible)`);
});
