// token-radar-01 round 7: farm plans — round 6's return-based economics with the deposit
// fixed and the expected airdrop discounted by token-odds.
//
// Round 6's lesson, measured on its own board: sizing the deposit by TVL ($50–$250)
// collapsed the farm economics — the expected airdrop is pro-rata by TVL, so a small
// deposit's share of the pool is cents (median $0.84), while the gas the plan charges
// is fixed per transaction, and 162 of 198 rows ended SKIP. A flat $1,000 deposit is
// the fix the numbers point at: the same fixed gas is now a small share of the position,
// the expected airdrop scales with the deposit, and the verdicts move from 162 SKIP to
// 64 SKIP with the median net ROI from -9.8% to +0.8%. The $1,000 is one flat size for
// every row — no row is asked for more than the position can return, and no row is
// starved by a deposit its own TVL dictated.
//
// The expected airdrop is the round 6 formula times the row's token-odds: 5% of the
// implied value, shared pro-rata by TVL, times P(the protocol records a token). The
// odds model is weak across time (time-split AUC 0.59), so the discount is honest
// rather than precise — it pulls the airdrop toward zero for the rows least likely
// ever to have a token, and it moves only 2 verdicts against the undiscounted flat
// $1,000 plan, so the deposit, not the odds, does the work. Everything else is round
// 6 unchanged: the hold sized by age, the category's action, gas per chain, gross
// yield from a per-category base APY, and the verdict from the net ROI alone
// (FARM at +10% or better, THIN between 0% and +10%, SKIP below 0%).

import type { SnapshotProtocol } from './model.ts';

/** The one flat deposit every farm plan asks for, in whole US dollars. */
export const DEPOSIT_USD = 1000;

export interface FarmStepCost {
  step: number;
  action: string;
  costUsd: number; // gas + fees for this step
  days: number; // how long this step takes / spans
  lockedUsd: number; // capital locked by this step
  grossYieldUsd: number; // yield this step earns over the plan
}

export interface FarmPlan {
  steps: string[]; // board.json farm_steps: 3-12 strings, 20-600 chars each
  costs: FarmStepCost[]; // the cost table the dashboard shows
  /** Round 7: the one flat deposit, $1,000 on every row. */
  depositUsd: number;
  days: number;
  totalCostUsd: number;
  totalLockedUsd: number;
  grossYieldUsd: number;
  expectedAirdropUsd: number;
  /** Round 7: the token-odds that discounted the expected airdrop. */
  tokenOdds: number;
  netUsd: number;
  netRoi: number; // net / locked
  verdict: 'FARM' | 'THIN' | 'SKIP';
}

export const AIRDROP_POOL_SHARE = 0.05;

/** Gas + fee tier per chain, in whole USD per transaction (model assumption). */
const CHAIN_TX_USD: Record<string, number> = {
  Ethereum: 6.0,
  Solana: 0.05,
  Base: 0.1,
  Arbitrum: 0.15,
  Optimism: 0.12,
  Polygon: 0.05,
  BSC: 0.1,
  Avalanche: 0.2,
  Sui: 0.02,
  Aptos: 0.02,
  Hyperliquid: 0.05,
  Sei: 0.02,
  Berachain: 0.1,
  Sonic: 0.05,
  Unichain: 0.1,
  Linea: 0.08,
  Scroll: 0.1,
  ZkSync: 0.12,
  Starknet: 0.2,
  Fantom: 0.05,
  Gnosis: 0.05,
  Celo: 0.02,
  Tron: 0.3,
  Bitcoin: 2.0,
};

const DEFAULT_TX_USD = 0.5;

/** Base APY assumption per category family (model assumption, printed on the page). */
const CATEGORY_APY: Record<string, number> = {
  Dexs: 0.14,
  Lending: 0.06,
  'Yield Aggregator': 0.16,
  Yield: 0.15,
  'Leveraged Farming': 0.22,
  Derivatives: 0.1,
  CDP: 0.05,
  'Liquidity Manager': 0.18,
  Farm: 0.2,
  RWA: 0.07,
  'Prediction Market': 0.04,
  'Risk Curators': 0.09,
  'Onchain Capital Allocator': 0.09,
  'Basis Trading': 0.12,
  Restaking: 0.08,
  'Staking Pool': 0.07,
  'Cross Chain Bridge': 0.03,
  Insurance: 0.05,
  Indexes: 0.08,
  Payments: 0.03,
  'Interest Rate Derivatives': 0.09,
  'Dual-Token Stablecoin': 0.11,
  'Collateral Markets': 0.06,
  'Anchor BTC': 0.05,
  'Decentralized BTC': 0.05,
  'CDP Manager': 0.05,
  CeDeFi: 0.1,
  'OTC Marketplace': 0.04,
  'Governance Incentives': 0.06,
  'Crypto Card Issuer': 0.03,
  'Stablecoin Wrapper': 0.06,
  Chain: 0.08,
  'Uncollateralized Lending': 0.1,
};

const DEFAULT_APY = 0.08;

function txCostUsd(chain: string): number {
  return CHAIN_TX_USD[chain] ?? DEFAULT_TX_USD;
}

function apyOf(p: SnapshotProtocol): number {
  return p.category !== null && CATEGORY_APY[p.category] !== undefined ? CATEGORY_APY[p.category]! : DEFAULT_APY;
}

/** The protocol's primary chain: the first its snapshot record names. */
function primaryChain(p: SnapshotProtocol): string {
  return p.chains.length > 0 ? p.chains[0]! : 'its home chain';
}

function money(n: number): string {
  return n >= 1000 ? `$${Math.round(n).toLocaleString('en-US')}` : `$${n.toFixed(2)}`;
}

function pct(x: number): string {
  return `${(x * 100).toFixed(1)}%`;
}

/** The deposit is flat: $1,000 on every row, whatever the protocol's TVL. */
export function capitalFor(_p: { tvl_usd: number }): number {
  return DEPOSIT_USD;
}

/** How long to hold, from the protocol's age: younger protocols get a longer qualifying window (round 3). */
export function holdDaysFor(age: number | null): number {
  if (age === null) return 30;
  if (age < 180) return 60;
  if (age < 365) return 45;
  return 30;
}

/** The category's one action, in the words a farmer can follow (round 3's seventeen branches). */
export function actionFor(p: { name: string; category: string | null }, capital: number, chain: string): string {
  const c = (p.category ?? '').toLowerCase();
  const name = p.name;
  if (c.includes('lend') || c.includes('cdp') || c.includes('collateral')) return `Supply $${capital} of USDC to ${name} on ${chain} and keep the position open.`;
  if (c.includes('dex') || c.includes('liquidity manager')) return `Provide $${capital} of liquidity to ${name}'s main pool on ${chain} and keep the position open.`;
  if (c.includes('yield aggregator') || c.includes('leveraged farm')) return `Deposit $${capital} into ${name}'s highest-TVL vault on ${chain} and keep the shares.`;
  if (c.includes('yield')) return `Deposit $${capital} into ${name}'s main yield strategy on ${chain} and keep the receipt.`;
  if (c.includes('bridge')) return `Bridge $${capital} of USDC to ${chain} through ${name} and use the bridged funds in its app.`;
  if (c.includes('liquid staking') || c.includes('restak') || c.includes('staking')) return `Stake $${capital} of the chain's staking asset through ${name} and keep the receipt token.`;
  if (c.includes('perpetual') || c.includes('derivative')) return `Deposit $${capital} of USDC as margin on ${name} and open one small hedged position.`;
  if (c.includes('basis')) return `Deposit $${capital} into ${name}'s basis vault on ${chain} and hold the yield-bearing receipt.`;
  if (c.includes('prediction')) return `Fund $${capital} and place one market position on ${name}.`;
  if (c.includes('curator') || c.includes('allocator')) return `Deposit $${capital} into a ${name} vault on ${chain} and keep the shares.`;
  if (c.includes('stable')) return `Mint or deposit $${capital} of the stable asset through ${name} on ${chain}.`;
  if (c.includes('rwa')) return `Mint $${capital} of the protocol's yield asset on ${chain} and hold it.`;
  if (c.includes('insurance')) return `Buy $${capital} of cover from ${name} on ${chain} and keep the policy.`;
  if (c.includes('chain')) return `Bridge $${capital} to ${name}'s chain and use one of its native apps each week.`;
  if (c.includes('index')) return `Buy $${capital} of the ${name} index token on ${chain} and hold it.`;
  if (c.includes('payment')) return `Move $${capital} through ${name} on ${chain} and use its app for one real payment.`;
  if (c.includes('farm')) return `Stake $${capital} of liquidity-provider tokens in ${name} on ${chain} and keep the position.`;
  return `Deposit $${capital} of USDC into ${name} on ${chain} and keep the position open.`;
}

/** The verdict in the words the plan shows, from the net ROI alone. */
function verdictText(verdict: FarmPlan['verdict'], deposit: number, netRoi: number): string {
  if (verdict === 'FARM') return `Verdict: FARM at full size — the net ROI is ${pct(netRoi)}, clearing +10%.`;
  if (verdict === 'THIN') return `Verdict: THIN — the plan pays, but at ${pct(netRoi)} net ROI, so halve the size to $${deposit / 2} and keep the same steps.`;
  return `Verdict: SKIP — the net ROI is ${pct(netRoi)}, so the plan's own costs eat the position before any token can pay for it.`;
}

/**
 * Build one protocol's farm plan: seven steps, each with its cost, duration,
 * locked capital and yield, plus the verdict from the net ROI. The implied
 * value is the pooled fit's number for this protocol (lib/model.ts); the age
 * is the row's age in days, or null when its listing date is unknown; the odds
 * is the row's fitted token-odds, 0..1, and it discounts the expected airdrop.
 * Steps 1–6 are round 3's personalised plan on a flat $1,000 deposit; step 7
 * nets round 6's economics — expected airdrop, gross yield and total cost —
 * into the verdict.
 */
export function farmPlan(p: SnapshotProtocol, implied: number, age: number | null, odds: number): FarmPlan {
  const chain = primaryChain(p);
  const gas = txCostUsd(chain);
  const apy = apyOf(p);
  const deposit = DEPOSIT_USD;
  const days = holdDaysFor(age);
  const weeks = Math.max(1, Math.ceil(days / 7));
  const grossYield = deposit * apy * (days / 365);
  const expectedAirdrop = AIRDROP_POOL_SHARE * implied * (deposit / p.tvl_usd) * odds;
  const action = actionFor(p, deposit, chain);

  const costs: FarmStepCost[] = [
    { step: 1, action: 'Fresh wallet + fund', costUsd: round2(gas * 2), days: 1, lockedUsd: 0, grossYieldUsd: 0 },
    { step: 2, action: 'Open position', costUsd: round2(gas * 2), days: 1, lockedUsd: deposit, grossYieldUsd: round2(grossYield) },
    { step: 3, action: 'Weekly qualifying actions', costUsd: round2(gas * weeks), days, lockedUsd: deposit, grossYieldUsd: 0 },
    { step: 4, action: `Hold position (${days}d)`, costUsd: 0, days, lockedUsd: deposit, grossYieldUsd: 0 },
    { step: 5, action: 'Check points / claim safely', costUsd: round2(gas), days: 1, lockedUsd: 0, grossYieldUsd: 0 },
    { step: 6, action: 'Farm log + two-step unwind', costUsd: round2(gas * 2), days: 1, lockedUsd: 0, grossYieldUsd: 0 },
    { step: 7, action: 'Verdict (netted economics)', costUsd: 0, days: 0, lockedUsd: 0, grossYieldUsd: 0 },
  ];

  const totalCostUsd = round2(costs.reduce((n, c) => n + c.costUsd, 0));
  const totalLockedUsd = deposit;
  const grossYieldUsd = round2(grossYield);
  const expectedAirdropUsd = round2(expectedAirdrop);
  const netUsd = round2(grossYieldUsd + expectedAirdropUsd - totalCostUsd);
  const netRoi = netUsd / totalLockedUsd;
  const verdict: FarmPlan['verdict'] = netRoi >= 0.1 ? 'FARM' : netRoi >= 0 ? 'THIN' : 'SKIP';

  const steps: string[] = [
    'Use a fresh wallet that holds only the funds you plan to farm, and keep its seed phrase offline.',
    action,
    'Make one qualifying action each week, such as a deposit, a borrow, a swap or a vote, and check the protocol\u2019s points page after each one.',
    `Hold the position for at least ${days} days so the activity is counted in more than one snapshot.`,
    'Before you withdraw, open the protocol\u2019s own points or rewards page and claim only from the link it publishes; never pay a fee to claim and never trust a link from a chat or an ad.',
    'Write the wallet, the dates and every transaction in a farm log, and unwind in two steps when the token launches so one bad exit does not take the whole position.',
    `Economics: expected airdrop ${money(expectedAirdropUsd)} (5% of the ${money(implied)} implied value, shared pro-rata by TVL, times token-odds ${odds.toFixed(2)}), gross yield ${money(grossYieldUsd)} over ${days} days, costs ${money(totalCostUsd)} — net ${money(netUsd)} (${pct(netRoi)}). ${verdictText(verdict, deposit, netRoi)}`,
  ];

  return { steps, costs, depositUsd: deposit, days, totalCostUsd, totalLockedUsd, grossYieldUsd, expectedAirdropUsd, tokenOdds: odds, netUsd, netRoi, verdict };
}

function round2(n: number): number {
  return Math.round(n * 100) / 100;
}

/** One-line summary of a plan's economics, for the board table. */
export function planSummary(plan: FarmPlan): string {
  return `${plan.verdict} · net ${money(plan.netUsd)} (${pct(plan.netRoi)}) on ${money(plan.totalLockedUsd)} locked, ${plan.days}d`;
}
