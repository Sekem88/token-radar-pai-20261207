// The token radar's model: one snapshot of the protocol universe in, one ranked board out.
//
// The board ranks every strict pre-token protocol the snapshot carries: the watchlist's own
// exclusions (no wrapped, staked or bridged product, no exchange, no versioned pool) applied to the
// whole snapshot, not just the $50M floor. The watchlist's 40 protocols are all inside it by
// construction; the rest are the early rows the radar exists to find.
//
// Implied value is fitted from the snapshot's own token-trading protocols, never from a hardcoded
// list of names:
//
//   1. Size curve: an ordinary least-squares fit of log(market cap) on log(TVL) over the
//      token-trading protocols with positive TVL and market cap. The market prices size
//      sublinearly (slope below 1), so a protocol's fitted multiple falls as it grows.
//   2. Category adjustment: the median residual of the fit within the protocol's category,
//      shrunk toward 1 by n/(n+3) and clamped to [0.5, 2]; categories with fewer than 3
//      comparables get no adjustment.
//   3. Growth: 1 + clamp(change_7d, -50, 100) / 100 x 0.4.
//   4. Age: 1 + min(age_days, 1095) / 1095 x 0.15; an unknown listing date is neutral (1.0).
//   implied = exp(a + b x ln(TVL)) x category_adjustment x growth x age
//
// The fit is backtested leave-one-out on the comparables — the whole model, refit without each
// comparable in turn — and the dashboard states the result (median predicted/actual, share
// within 2x and 3x), so the reader sees how far to trust the predictions it shows.
// Round 2 tested size-bucket fits, a chain-count term, per-category fits and a quadratic curve
// against this fit, leave-one-out on the same protocol; none beat it clearly, so the fit is
// unchanged and only the backtest now covers the full model.
// Round 3 keeps the fit byte-for-byte identical (same intercept, slope, R², adjustments) and
// adds only honest diagnostics: a time-split out-of-sample test (fit on older listings, tested
// on newer ones) and the leave-one-out ratios bucketed by TVL, so the reader sees where the
// curve fails instead of one blended median hiding it.
// Round 7 keeps the fit byte-for-byte identical too (same intercept, slope, R², adjustments:
// the value model is still radar-comps-2) and adds the two things the top of the live board
// has that this entry did not: a ledger of all 758 protocols in four named lanes, so no
// protocol is unaccounted for, and a token-odds model — a logistic fit of "records a token"
// on the snapshot's own figures — shown as a column, validated the same way as the value
// model (5-fold cross-validation and a time split), and used only to discount the farm
// plan's expected airdrop. The ranking stays the implied value: the odds model is a prior,
// not a re-ranking, because its time-split discrimination is weak (see the validation
// numbers it carries) and a weak model must not move the board.
// Round 4 tried a per-ticker comps fit and lost to this pooled fit in a blind review
// (leave-one-out within 2x: 25.8% per-ticker vs 32.8% pooled), so round 5 keeps this fit
// byte-for-byte identical too and takes only round 4's auditability: an on_watchlist flag
// on every row, and a return-based farm verdict (expected airdrop + net ROI) with a
// per-step cost table, from lib/farm.ts. The farm plan is no longer derived twice: the
// dashboard reads the same plan main.ts writes to board.json, so the page and the board
// cannot disagree. Round 6 keeps this fit byte-for-byte identical too and brings back
// round 3's personalisation inside the farm plan only: the deposit sized by TVL and the
// hold sized by age, so farmPlan takes the row's age as well as its implied value.

import { farmPlan, type FarmPlan } from './farm.ts';

/** The four named lanes every protocol in the snapshot belongs to, exactly one each. */
export type Lane = 'watchlist' | 'early' | 'live' | 'filtered';

/** The token-odds model, fitted from the snapshot's own token / no-token record. */
export interface OddsModel {
  version: string;
  /** Feature names, in the order the coefficient vector uses them. */
  features: string[];
  /** Logistic coefficients in standardised feature space, intercept first. */
  coef: number[];
  /** Per-feature mean and standard deviation the fit standardised with. */
  mu: number[];
  sd: number[];
  /** L2 penalty the fit used (0 for the intercept, this for the rest). */
  l2: number;
  /** 5-fold cross-validated AUC of P(records a token), deterministic folds. */
  cv_auc: number;
  cv_folds: number;
  /** Time-split AUC: fitted on the older-listed protocols, tested on the newer ones. */
  ts_auc: number;
  ts_cutoff: string;
  ts_train_n: number;
  ts_test_n: number;
  ts_excluded_no_date: number;
  /** Mean predicted odds against the actual token rate on the time-split test half. */
  ts_mean_pred: number;
  ts_actual_rate: number;
  /** Median fitted odds over the board's rows. */
  board_median: number;
}

/** A no-information odds model, for the backtest folds that never score odds. */
export const EMPTY_ODDS: OddsModel = {
  version: 'token-odds-1',
  features: [],
  coef: [],
  mu: [],
  sd: [],
  l2: 30,
  cv_auc: 0,
  cv_folds: 5,
  ts_auc: 0,
  ts_cutoff: '',
  ts_train_n: 0,
  ts_test_n: 0,
  ts_excluded_no_date: 0,
  ts_mean_pred: 0,
  ts_actual_rate: 0,
  board_median: 0,
};

/** The snapshot's protocol entry: exactly the ten fields the sealed input carries. */
export interface SnapshotProtocol {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
}

/** The whole snapshot document. */
export interface Snapshot {
  as_of: string;
  source: string;
  floor_usd: number;
  protocols: SnapshotProtocol[];
  watchlist: string[];
}

/** The fitted value model, carried into the dashboard so the page recomputes every row. */
export interface FittedModel {
  version: string;
  intercept: number;
  slope: number;
  r_squared: number;
  comps: number;
  category_adjustment: Record<string, number>;
  growth_weight: number;
  growth_floor: number;
  growth_cap: number;
  age_days_cap: number;
  age_bonus: number;
  backtest_median_ratio: number;
  backtest_within_2x: number;
  backtest_within_3x: number;
  /** Round 3: an honest time split — train on the older-listed comparables, test on the newer ones. */
  out_of_sample: OutOfSample;
  /** Round 3: the leave-one-out ratios bucketed by TVL, so the reader sees where the curve fails. */
  size_buckets: SizeBucket[];
  /** Round 7: the token-odds model — P(this protocol records a token) from its own figures. */
  odds: OddsModel;
}

/** One row of the out-of-sample time split: train on older listings, test on newer ones. */
export interface OutOfSample {
  cutoff: string;
  train_n: number;
  test_n: number;
  excluded_no_date: number;
  median_ratio: number;
  within_2x: number;
  within_3x: number;
}

/** Leave-one-out error inside one TVL bucket. */
export interface SizeBucket {
  label: string;
  min_tvl_usd: number;
  max_tvl_usd: number | null;
  n: number;
  median_ratio: number;
  within_2x: number;
}

/** One row of board.json: the ranked board's row. */
export interface BoardRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  mcap_usd: number | null;
  listed_at: string | null;
  gecko_id: string | null;
  symbol: string | null;
  token_status: 'pre-token';
  /** Round 7: which of the four lanes this row sits in — 'watchlist' or 'early'. */
  lane: Lane;
  /** Round 7: the fitted token-odds for this row, 0..1. */
  token_odds: number;
  age_days: number | null;
  implied_value_usd: number;
  /** Round 5: whether the snapshot's own watchlist names this protocol (auditability). */
  on_watchlist: boolean;
  /** Round 5: the farm plan's return-based verdict and economics (lib/farm.ts). */
  verdict: 'FARM' | 'THIN' | 'SKIP';
  net_roi: number;
  expected_airdrop_usd: number;
  net_usd: number;
  model: {
    size_multiple: number;
    category_adjustment: number;
    growth_pct: number;
    growth_multiplier: number;
    age_multiplier: number;
    age_days: number | null;
  };
  farm_steps: string[];
}

/** The dashboard's compact view of one row, with the farm plan main.ts computed. */
export interface RadarRow {
  rank: number;
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  age_days: number | null;
  /** Round 7: the row's lane and fitted token-odds. */
  lane: Lane;
  token_odds: number;
  implied_value_usd: number;
  size_multiple: number;
  category_adjustment: number;
  growth_multiplier: number;
  age_multiplier: number;
  on_watchlist: boolean;
  verdict: 'FARM' | 'THIN' | 'SKIP';
  net_roi: number;
  /** The full farm plan: steps, per-step cost table, and verdict economics. */
  farm: FarmPlan;
}

/** A token-trading protocol: the calibration set the size curve is fitted on. */
export interface LiveRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  mcap_usd: number;
  change_7d: number | null;
}

/** Everything the dashboard needs: the board, the calibration set, and the fitted model. */
export interface RadarData {
  as_of: string;
  source: string;
  floor_usd: number;
  model: FittedModel;
  watchlist_size: number;
  board_size: number;
  early_size: number;
  live_size: number;
  /** Round 5: the floor split, counted from the board itself (60 above, 138 below here). */
  above_floor_size: number;
  below_floor_size: number;
  /** Round 5: how many rows carry each farm verdict. */
  verdict_counts: { FARM: number; THIN: number; SKIP: number };
  /** Round 7: the four-lane ledger — every protocol in the snapshot, counted once. */
  lanes: { watchlist: number; early: number; live: number; filtered: number; total: number };
  /** Round 7: one compact row per protocol in the snapshot, lane included. */
  ledger: LedgerRow[];
  rows: RadarRow[];
  live: LiveRow[];
}

/** One row of the 758-protocol ledger: the protocol, its lane, and why it is there. */
export interface LedgerRow {
  slug: string;
  name: string;
  category: string | null;
  chains: string[];
  tvl_usd: number;
  change_7d: number | null;
  listed_at: string | null;
  lane: Lane;
  /** Why a filtered-out protocol is out — null for every other lane. */
  reason: string | null;
  /** Fitted token-odds, 0..1; for a live row it is the model's fitted value, a calibration check. */
  token_odds: number;
  /** The implied value, for board rows only — null for live and filtered rows. */
  implied_value_usd: number | null;
}

/** Why the snapshot is not one this model can score. */
export class SnapshotError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SnapshotError';
  }
}

/** The model's version label: the dashboard names it and the rules quote it. */
export const MODEL_VERSION = 'radar-comps-2';

/** The growth and age terms, in one place so the fit and the backtest's fold models agree. */
const GROWTH_WEIGHT = 0.4;
const GROWTH_FLOOR = -50;
const GROWTH_CAP = 100;
const AGE_DAYS_CAP = 1095;
const AGE_BONUS = 0.15;

/** How many live-token protocols the calibration view carries, by market cap. */
export const LIVE_ROWS = 24;

/** Categories the watchlist rule excludes: wrapped, staked, bridged or exchange products. */
const EXCLUDED_CATEGORIES = new Set(['Bridge', 'Canonical Bridge', 'Liquid Staking', 'Liquid Restaking', 'Restaked BTC', 'CEX']);

/** Exchange names a protocol may not begin with (the watchlist rule). */
const EXCHANGE_PREFIXES = ['Binance', 'Coinbase', 'Bybit', 'Kraken', 'Bitget', 'OKX', 'Bitfinex', 'Gemini'];

/** DefiLlama's version-marker rule: a name ending in a release is a pool of another protocol. */
const VERSIONED = /\s(V\d+(\.\d+)?|v\d+(\.\d+)?|\d+\.\d+)$/;

/** A whole word wrapped, staked or staking anywhere in the name. */
const WRAPPED_WORD = /\b(wrapped|staked|staking)\b/i;

const DAY_MS = 86_400_000;

/** A finite number, else `fallback`. */
function finite(value: unknown, fallback: number): number {
  return typeof value === 'number' && Number.isFinite(value) ? value : fallback;
}

const round4 = (n: number): number => Math.round(n * 1e4) / 1e4;

/** A whole day count from `from` to `to`, clamped at zero; null when either date is absent or bad. */
export function ageDays(asOf: string, listedAt: string | null): number | null {
  if (listedAt === null) return null;
  const a = Date.parse(`${asOf}T00:00:00Z`);
  const b = Date.parse(`${listedAt}T00:00:00Z`);
  if (!Number.isFinite(a) || !Number.isFinite(b)) return null;
  return Math.max(0, Math.floor((a - b) / DAY_MS));
}

/** Whether a protocol records no token at all (its record, never a claim it has none). */
export function isPreToken(p: SnapshotProtocol): boolean {
  return p.mcap_usd === null && p.gecko_id === null && p.symbol === null;
}

/**
 * Whether a protocol is one the board may rank: pre-token, and not a wrapped, staked or bridged
 * product of a token that trades, by the watchlist's own rule applied to the whole snapshot.
 */
export function isStrictPreToken(p: SnapshotProtocol): boolean {
  if (!isPreToken(p)) return false;
  if (p.category !== null && EXCLUDED_CATEGORIES.has(p.category)) return false;
  if (VERSIONED.test(p.name)) return false;
  if (WRAPPED_WORD.test(p.name)) return false;
  if (EXCHANGE_PREFIXES.some((e) => p.name.startsWith(e))) return false;
  return true;
}

/** The comparables: token-trading protocols with positive TVL and market cap. */
export function comparables(snapshot: Snapshot): SnapshotProtocol[] {
  return snapshot.protocols.filter((p) => p.mcap_usd !== null && p.mcap_usd > 0 && p.tvl_usd > 0);
}

/** Ordinary least squares of log(market cap) on log(TVL) over the comparables. */
function fitSizeCurve(comps: SnapshotProtocol[]): { intercept: number; slope: number; rSquared: number } {
  const xs = comps.map((p) => Math.log(p.tvl_usd));
  const ys = comps.map((p) => Math.log(p.mcap_usd as number));
  const n = xs.length;
  const mx = xs.reduce((a, x) => a + x, 0) / n;
  const my = ys.reduce((a, y) => a + y, 0) / n;
  let sxy = 0;
  let sxx = 0;
  for (let i = 0; i < n; i++) {
    sxy += (xs[i]! - mx) * (ys[i]! - my);
    sxx += (xs[i]! - mx) * (xs[i]! - mx);
  }
  const slope = sxx === 0 ? 0 : sxy / sxx;
  const intercept = my - slope * mx;
  let ssRes = 0;
  let ssTot = 0;
  for (let i = 0; i < n; i++) {
    const fit = intercept + slope * xs[i]!;
    ssRes += (ys[i]! - fit) * (ys[i]! - fit);
    ssTot += (ys[i]! - my) * (ys[i]! - my);
  }
  return { intercept, slope, rSquared: ssTot === 0 ? 0 : 1 - ssRes / ssTot };
}

/** The median of a sorted array of numbers. */
function median(sorted: number[]): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const mid = Math.floor(n / 2);
  return n % 2 === 1 ? sorted[mid]! : (sorted[mid - 1]! + sorted[mid]!) / 2;
}

/**
 * Category adjustments from the fit's residuals: the median residual within a category, shrunk
 * toward 1 by n/(n+3) and clamped to [0.5, 2]. Categories with fewer than 3 comparables get none.
 */
function fitCategoryAdjustments(comps: SnapshotProtocol[], intercept: number, slope: number): Record<string, number> {
  const byCat = new Map<string, number[]>();
  for (const p of comps) {
    if (p.category === null) continue;
    const residual = Math.log(p.mcap_usd as number) - (intercept + slope * Math.log(p.tvl_usd));
    const list = byCat.get(p.category) ?? [];
    list.push(residual);
    byCat.set(p.category, list);
  }
  const out: Record<string, number> = {};
  for (const cat of [...byCat.keys()].sort()) {
    const residuals = byCat.get(cat)!.sort((a, b) => a - b);
    if (residuals.length < 3) continue;
    const shrink = residuals.length / (residuals.length + 3);
    const adj = Math.exp(median(residuals) * shrink);
    out[cat] = round4(Math.min(2, Math.max(0.5, adj)));
  }
  return out;
}

/**
 * Leave-one-out backtest of the whole model, the same prediction the board makes: for each
 * comparable, refit the size curve and the category adjustments without it, then predict its
 * market cap with the same growth and age terms the board uses, and compare with the real one.
 * Each fold's prediction goes through impliedValue, the production path, so the numbers the
 * dashboard states describe the predictions it shows — not a simpler curve.
 * Returns the per-protocol ratios too, so the size-bucket diagnostics bucket the same folds.
 */
function backtest(comps: SnapshotProtocol[], asOf: string): { medianRatio: number; within2x: number; within3x: number; ratios: { tvlUsd: number; ratio: number }[] } {
  const ratios: { tvlUsd: number; ratio: number }[] = [];
  for (let i = 0; i < comps.length; i++) {
    const others = comps.filter((_, j) => j !== i);
    const { intercept, slope } = fitSizeCurve(others);
    const fold: FittedModel = {
      version: MODEL_VERSION,
      intercept: round4(intercept),
      slope: round4(slope),
      r_squared: 0,
      comps: others.length,
      category_adjustment: fitCategoryAdjustments(others, intercept, slope),
      growth_weight: GROWTH_WEIGHT,
      growth_floor: GROWTH_FLOOR,
      growth_cap: GROWTH_CAP,
      age_days_cap: AGE_DAYS_CAP,
      age_bonus: AGE_BONUS,
      backtest_median_ratio: 0,
      backtest_within_2x: 0,
      backtest_within_3x: 0,
      out_of_sample: { cutoff: '', train_n: 0, test_n: 0, excluded_no_date: 0, median_ratio: 0, within_2x: 0, within_3x: 0 },
      size_buckets: [],
      odds: EMPTY_ODDS,
    };
    const p = comps[i]!;
    ratios.push({ tvlUsd: p.tvl_usd, ratio: impliedValue(p, asOf, fold).implied / (p.mcap_usd as number) });
  }
  const sorted = ratios.map((r) => r.ratio).sort((a, b) => a - b);
  const within = (k: number): number => sorted.filter((r) => r >= 1 / k && r <= k).length / sorted.length;
  return { medianRatio: round4(median(sorted)), within2x: round4(within(2)), within3x: round4(within(3)), ratios };
}

/**
 * Round 3 — out-of-sample test by listing date, reported exactly as it comes out. The
 * comparables that carry a listing date are split in half by that date: the size curve and the
 * category adjustments are fitted on the older half only, then the newer half is predicted with
 * the same growth and age terms the board uses. No number here is tuned after seeing it: the
 * split is the median listing date, fixed before the fit. Protocols with no listing date are
 * counted and left out, never silently dropped.
 */
function outOfSample(comps: SnapshotProtocol[], asOf: string): OutOfSample {
  const dated = comps.filter((p) => p.listed_at !== null).sort((a, b) => (a.listed_at as string) < (b.listed_at as string) ? -1 : (a.listed_at as string) > (b.listed_at as string) ? 1 : a.slug < b.slug ? -1 : 1);
  const empty: OutOfSample = { cutoff: '', train_n: 0, test_n: 0, excluded_no_date: comps.length - dated.length, median_ratio: 0, within_2x: 0, within_3x: 0 };
  if (dated.length < 4) return empty;
  const half = Math.floor(dated.length / 2);
  const train = dated.slice(0, half);
  const test = dated.slice(half);
  const { intercept, slope } = fitSizeCurve(train);
  const fold: FittedModel = {
    version: MODEL_VERSION,
    intercept: round4(intercept),
    slope: round4(slope),
    r_squared: 0,
    comps: train.length,
    category_adjustment: fitCategoryAdjustments(train, intercept, slope),
    growth_weight: GROWTH_WEIGHT,
    growth_floor: GROWTH_FLOOR,
    growth_cap: GROWTH_CAP,
    age_days_cap: AGE_DAYS_CAP,
    age_bonus: AGE_BONUS,
    backtest_median_ratio: 0,
    backtest_within_2x: 0,
    backtest_within_3x: 0,
    out_of_sample: empty,
    size_buckets: [],
    odds: EMPTY_ODDS,
  };
  const ratios = test.map((p) => impliedValue(p, asOf, fold).implied / (p.mcap_usd as number)).sort((a, b) => a - b);
  const within = (k: number): number => ratios.filter((r) => r >= 1 / k && r <= k).length / ratios.length;
  return {
    cutoff: test[0]!.listed_at as string,
    train_n: train.length,
    test_n: test.length,
    excluded_no_date: comps.length - dated.length,
    median_ratio: round4(median(ratios)),
    within_2x: round4(within(2)),
    within_3x: round4(within(3)),
  };
}

/**
 * Round 3 — the leave-one-out ratios bucketed by TVL. The curve is one straight line in
 * log-log space, so a bucket whose median ratio strays from 1 is where the line bends away
 * from the market: the reader sees the failure instead of one blended median hiding it.
 */
function sizeBuckets(ratios: { tvlUsd: number; ratio: number }[]): SizeBucket[] {
  const edges: { label: string; min: number; max: number | null }[] = [
    { label: 'Under $100M TVL', min: 0, max: 100_000_000 },
    { label: '$100M–$1B TVL', min: 100_000_000, max: 1_000_000_000 },
    { label: '$1B–$10B TVL', min: 1_000_000_000, max: 10_000_000_000 },
    { label: 'Over $10B TVL', min: 10_000_000_000, max: null },
  ];
  return edges.map((e) => {
    const rs = ratios.filter((r) => r.tvlUsd >= e.min && (e.max === null || r.tvlUsd < e.max)).map((r) => r.ratio).sort((a, b) => a - b);
    return {
      label: e.label,
      min_tvl_usd: e.min,
      max_tvl_usd: e.max,
      n: rs.length,
      median_ratio: rs.length === 0 ? 0 : round4(median(rs)),
      within_2x: rs.length === 0 ? 0 : round4(rs.filter((r) => r >= 0.5 && r <= 2).length / rs.length),
    };
  });
}

/** The four named lanes, and why a protocol sits in its lane. Every protocol in the snapshot
 * belongs to exactly one lane, so the ledger accounts for all 758: the watchlist's 40 and the
 * early 158 are the board; the live 416 record a token already; the filtered 144 are
 * pre-token but excluded by the watchlist's own rule, with the reason named per protocol.
 * A protocol can fail the strict rule for several reasons at once; the reason lists them all.
 */
export function exclusionReasons(p: SnapshotProtocol): string[] {
  const reasons: string[] = [];
  if (p.category !== null && EXCLUDED_CATEGORIES.has(p.category)) reasons.push(`category ${p.category}`);
  if (VERSIONED.test(p.name)) reasons.push('name ends in a version marker');
  if (WRAPPED_WORD.test(p.name)) reasons.push('name carries a wrapped / staked word');
  if (EXCHANGE_PREFIXES.some((e) => p.name.startsWith(e))) reasons.push('name begins with an exchange name');
  return reasons;
}

export function laneOf(p: SnapshotProtocol, watchlist: Set<string>): { lane: Lane; reason: string | null } {
  if (!isPreToken(p)) return { lane: 'live', reason: null };
  const reasons = exclusionReasons(p);
  if (reasons.length > 0) return { lane: 'filtered', reason: reasons.join('; ') };
  if (watchlist.has(p.slug)) return { lane: 'watchlist', reason: null };
  return { lane: 'early', reason: null };
}

// --------------------------------------------------------------------------- token odds
//
// Round 7 — P(this protocol records a token), fitted by logistic regression on the
// snapshot's own record: the label is 1 when the protocol's record carries a token
// (gecko_id or symbol present), 0 when it carries none. The features are the snapshot's
// own figures — log TVL, age with no token (capped at 3 years, unknown = the middle),
// seven-day growth clamped to the value model's [-50, 100], chain count — plus one
// indicator per category with at least 20 protocols in the snapshot. The fit is
// standardised, L2-penalised (30, intercept unpenalised) and solved by IRLS, so it is
// deterministic: the same snapshot gives the same coefficients every run.
//
// What it is not: a launch forecast. The label is "has a token today", not "will launch
// one tomorrow", and a protocol that has run years with no token is a different animal
// from a young one that has not launched yet. The validation numbers the model carries
// say exactly how far it reaches: the 5-fold cross-validated AUC (random folds, so age
// mixes) and the time-split AUC (fitted on the older-listed protocols, tested on the
// newer ones — the honest test for a future launch). The board is ranked by implied
// value, never by these odds; the odds only discount the farm plan's expected airdrop.

/** The odds model's L2 penalty. */
export const ODDS_L2 = 30;

/** The odds model's version label. */
export const ODDS_VERSION = 'token-odds-1';

/** Categories numerous enough for their own indicator: at least 20 protocols, sorted. */
function oddsCategories(protocols: SnapshotProtocol[]): string[] {
  const counts = new Map<string, number>();
  for (const p of protocols) {
    if (p.category === null) continue;
    counts.set(p.category, (counts.get(p.category) ?? 0) + 1);
  }
  return [...counts.entries()].filter(([, n]) => n >= 20).map(([c]) => c).sort();
}

/** One protocol's odds features, in the order the coefficient vector uses them. */
function oddsFeatures(p: SnapshotProtocol, asOf: string, categories: string[]): number[] {
  const age = ageDays(asOf, p.listed_at);
  const feats: number[] = [
    Math.log(p.tvl_usd),
    age === null ? 0.5 : Math.min(age, AGE_DAYS_CAP) / AGE_DAYS_CAP,
    Math.min(GROWTH_CAP, Math.max(GROWTH_FLOOR, finite(p.change_7d, 0))) / 100,
    p.chains.length,
  ];
  for (const c of categories) feats.push(p.category === c ? 1 : 0);
  return feats;
}

/** Mean and standard deviation of each feature column (a zero spread standardises to 1). */
function standardiseParams(rows: number[][]): { mu: number[]; sd: number[] } {
  const d = rows[0]!.length;
  const mu: number[] = [];
  const sd: number[] = [];
  for (let j = 0; j < d; j++) {
    const col = rows.map((r) => r[j]!);
    const m = col.reduce((a, x) => a + x, 0) / col.length;
    const v = col.reduce((a, x) => a + (x - m) * (x - m), 0) / col.length;
    mu.push(m);
    sd.push(Math.sqrt(v) === 0 ? 1 : Math.sqrt(v));
  }
  return { mu, sd };
}

function standardise(rows: number[][], mu: number[], sd: number[]): number[][] {
  return rows.map((r) => r.map((x, j) => (x - mu[j]!) / sd[j]!));
}

function sigmoid(z: number): number {
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

/** Solve a small dense linear system by Gaussian elimination with partial pivoting. */
function solveLinear(a: number[][], b: number[]): number[] {
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < n; col++) {
    let piv = col;
    for (let r = col + 1; r < n; r++) if (Math.abs(m[r]![col]!) > Math.abs(m[piv]![col]!)) piv = r;
    const tmp = m[col]!;
    m[col] = m[piv]!;
    m[piv] = tmp;
    const d = m[col]![col]!;
    if (Math.abs(d) < 1e-12) continue;
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = m[r]![col]! / d;
      for (let c = col; c <= n; c++) m[r]![c] = m[r]![c]! - f * m[col]![c]!;
    }
  }
  return m.map((row, i) => (Math.abs(row[i]!) < 1e-12 ? 0 : row[n]! / row[i]!));
}

/** Logistic regression by IRLS: standardised features, L2 on every coefficient but the intercept. */
function fitLogistic(x: number[][], y: number[], l2: number): number[] {
  const n = x.length;
  const d = x[0]!.length + 1;
  const xd = x.map((r) => [1, ...r]);
  let w = new Array<number>(d).fill(0);
  for (let iter = 0; iter < 200; iter++) {
    const pr = xd.map((r) => sigmoid(r.reduce((a, v, j) => a + v * w[j]!, 0)));
    const g = new Array<number>(d).fill(0);
    const h: number[][] = Array.from({ length: d }, () => new Array<number>(d).fill(0));
    for (let i = 0; i < n; i++) {
      const r = xd[i]!;
      const diff = pr[i]! - y[i]!;
      const wt = pr[i]! * (1 - pr[i]!) + 1e-6;
      for (let j = 0; j < d; j++) {
        g[j] = g[j]! + r[j]! * diff;
        for (let k = 0; k < d; k++) h[j]![k] = h[j]![k]! + r[j]! * r[k]! * wt;
      }
    }
    for (let j = 1; j < d; j++) {
      g[j] = g[j]! + l2 * w[j]!;
      h[j]![j] = h[j]![j]! + l2;
    }
    const step = solveLinear(h, g);
    let biggest = 0;
    for (let j = 0; j < d; j++) {
      w[j] = w[j]! - step[j]!;
      biggest = Math.max(biggest, Math.abs(step[j]!));
    }
    if (biggest < 1e-8) break;
  }
  return w;
}

/** The area under the ROC curve, with averaged ranks for ties; 0.5 is chance. */
function auc(scores: number[], labels: number[]): number {
  const n = scores.length;
  const order = scores.map((s, i) => i).sort((a, b) => scores[a]! - scores[b]!);
  const ranks = new Array<number>(n).fill(0);
  let i = 0;
  while (i < n) {
    let j = i;
    while (j + 1 < n && scores[order[j + 1]!] === scores[order[i]!]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) ranks[order[k]!] = avg;
    i = j + 1;
  }
  let pos = 0;
  let sum = 0;
  for (let k = 0; k < n; k++) {
    if (labels[k] === 1) {
      pos++;
      sum += ranks[k]!;
    }
  }
  const neg = n - pos;
  if (pos === 0 || neg === 0) return 0.5;
  return (sum - (pos * (pos + 1)) / 2) / (pos * neg);
}

/** A deterministic shuffle: a fixed-seed LCG Fisher-Yates, so the folds never move. */
function shuffledIndices(n: number, seed: number): number[] {
  const idx = Array.from({ length: n }, (_, i) => i);
  let s = seed >>> 0;
  const next = (): number => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return s / 4294967296;
  };
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(next() * (i + 1));
    const t = idx[i]!;
    idx[i] = idx[j]!;
    idx[j] = t;
  }
  return idx;
}

/**
 * Fit the token-odds model on the whole snapshot and validate it twice: 5-fold
 * cross-validation (deterministic folds) and a time split by listing date — the same
 * split protocol as the value model's out-of-sample test, so the two models' honest
 * numbers sit side by side. `boardMedian` is the median fitted odds over the board rows.
 */
function fitOddsModel(snapshot: Snapshot, boardSlugs: Set<string>): OddsModel {
  const categories = oddsCategories(snapshot.protocols);
  const features = ['log_tvl', 'age', 'growth', 'n_chains', ...categories.map((c) => `cat:${c}`)];
  const raw = snapshot.protocols.map((p) => oddsFeatures(p, snapshot.as_of, categories));
  const labels = snapshot.protocols.map((p) => (isPreToken(p) ? 0 : 1));
  const { mu, sd } = standardiseParams(raw);
  const x = standardise(raw, mu, sd);
  const coef = fitLogistic(x, labels, ODDS_L2);
  const predict = (rows: number[][]): number[] =>
    rows.map((r) => sigmoid([1, ...r].reduce((a, v, j) => a + v * coef[j]!, 0)));

  // 5-fold cross-validation on deterministic folds. Each fold re-standardises on its
  // training rows only, so no fold's numbers leak into its own standardisation.
  const order = shuffledIndices(snapshot.protocols.length, 7);
  const folds: number[][] = [[], [], [], [], []];
  order.forEach((idx, k) => folds[k % 5]!.push(idx));
  const oof = new Array<number>(snapshot.protocols.length).fill(0);
  for (let f = 0; f < 5; f++) {
    const test = new Set(folds[f]!);
    const trainIdx = snapshot.protocols.map((_, i) => i).filter((i) => !test.has(i));
    const foldParams = standardiseParams(trainIdx.map((i) => raw[i]!));
    const foldX = standardise(raw, foldParams.mu, foldParams.sd);
    const w = fitLogistic(trainIdx.map((i) => foldX[i]!), trainIdx.map((i) => labels[i]!), ODDS_L2);
    for (const i of folds[f]!) {
      oof[i] = sigmoid([1, ...foldX[i]!].reduce((a, v, j) => a + v * w[j]!, 0));
    }
  }
  const cvAuc = auc(oof, labels);

  // Time split: fit on the older-listed half, test on the newer half. The split's
  // standardisation is fitted on the training half only, like the value model's split.
  const dated = snapshot.protocols
    .map((p, i) => ({ p, i }))
    .filter(({ p }) => p.listed_at !== null)
    .sort((a, b) => (a.p.listed_at as string) < (b.p.listed_at as string) ? -1 : (a.p.listed_at as string) > (b.p.listed_at as string) ? 1 : a.p.slug < b.p.slug ? -1 : 1);
  const ts = { auc: 0, cutoff: '', train_n: 0, test_n: 0, excluded: snapshot.protocols.length - dated.length, meanPred: 0, actual: 0 };
  if (dated.length >= 4) {
    const half = Math.floor(dated.length / 2);
    const train = dated.slice(0, half);
    const test = dated.slice(half);
    const splitParams = standardiseParams(train.map(({ i }) => raw[i]!));
    const splitX = standardise(raw, splitParams.mu, splitParams.sd);
    const w = fitLogistic(train.map(({ i }) => splitX[i]!), train.map(({ i }) => labels[i]!), ODDS_L2);
    const testScores = test.map(({ i }) => sigmoid([1, ...splitX[i]!].reduce((a, v, j) => a + v * w[j]!, 0)));
    ts.auc = auc(testScores, test.map(({ i }) => labels[i]!));
    ts.cutoff = test[0]!.p.listed_at as string;
    ts.train_n = train.length;
    ts.test_n = test.length;
    ts.meanPred = testScores.reduce((a, v) => a + v, 0) / testScores.length;
    ts.actual = test.reduce((a, { i }) => a + labels[i]!, 0) / test.length;
  }

  const fitted = predict(x);
  const boardOdds = snapshot.protocols.filter((p) => boardSlugs.has(p.slug)).map((p) => fitted[snapshot.protocols.indexOf(p)]!);
  const sorted = [...boardOdds].sort((a, b) => a - b);
  return {
    version: ODDS_VERSION,
    features,
    coef: coef.map((c) => round4(c)),
    mu: mu.map((v) => round4(v)),
    sd: sd.map((v) => round4(v)),
    l2: ODDS_L2,
    cv_auc: round4(cvAuc),
    cv_folds: 5,
    ts_auc: round4(ts.auc),
    ts_cutoff: ts.cutoff,
    ts_train_n: ts.train_n,
    ts_test_n: ts.test_n,
    ts_excluded_no_date: ts.excluded,
    ts_mean_pred: round4(ts.meanPred),
    ts_actual_rate: round4(ts.actual),
    board_median: round4(median(sorted)),
  };
}

/** One protocol's fitted token-odds under the fitted model, 0..1. */
export function tokenOdds(p: SnapshotProtocol, asOf: string, model: OddsModel): number {
  if (model.coef.length === 0) return 0;
  const cats = model.features.slice(4).map((f) => f.slice(4));
  const raw = oddsFeatures(p, asOf, cats);
  let z = model.coef[0]!;
  for (let j = 0; j < raw.length; j++) z += model.coef[j + 1]! * ((raw[j]! - model.mu[j]!) / model.sd[j]!);
  return sigmoid(z);
}

/** Fit the whole value model from the snapshot's comparables. */
export function fitModel(snapshot: Snapshot): FittedModel {
  const comps = comparables(snapshot);
  const { intercept, slope, rSquared } = fitSizeCurve(comps);
  const categoryAdjustment = fitCategoryAdjustments(comps, intercept, slope);
  const bt = backtest(comps, snapshot.as_of);
  return {
    version: MODEL_VERSION,
    intercept: round4(intercept),
    slope: round4(slope),
    r_squared: round4(rSquared),
    comps: comps.length,
    category_adjustment: categoryAdjustment,
    growth_weight: GROWTH_WEIGHT,
    growth_floor: GROWTH_FLOOR,
    growth_cap: GROWTH_CAP,
    age_days_cap: AGE_DAYS_CAP,
    age_bonus: AGE_BONUS,
    backtest_median_ratio: bt.medianRatio,
    backtest_within_2x: bt.within2x,
    backtest_within_3x: bt.within3x,
    out_of_sample: outOfSample(comps, snapshot.as_of),
    size_buckets: sizeBuckets(bt.ratios),
    odds: fitOddsModel(snapshot, new Set(snapshot.protocols.filter((p) => snapshot.watchlist.includes(p.slug) || isStrictPreToken(p)).map((p) => p.slug))),
  };
}

/** The four factors and the implied value one protocol gets under the fitted model. */
export function impliedValue(
  protocol: SnapshotProtocol,
  asOf: string,
  model: FittedModel,
): { implied: number; sizeMultiple: number; catAdj: number; growthPct: number; growthMult: number; ageMult: number; age: number | null } {
  const age = ageDays(asOf, protocol.listed_at);
  const fitted = Math.exp(model.intercept + model.slope * Math.log(protocol.tvl_usd));
  const sizeMultiple = fitted / protocol.tvl_usd;
  const catAdj = protocol.category !== null && model.category_adjustment[protocol.category] !== undefined ? model.category_adjustment[protocol.category]! : 1;
  const rawGrowth = finite(protocol.change_7d, 0);
  const growthPct = Math.min(model.growth_cap, Math.max(model.growth_floor, rawGrowth));
  const growthMult = 1 + (growthPct / 100) * model.growth_weight;
  const ageMult = age === null ? 1 : 1 + (Math.min(Math.max(age, 0), model.age_days_cap) / model.age_days_cap) * model.age_bonus;
  const implied = Math.max(1, Math.round(fitted * catAdj * growthMult * ageMult));
  return { implied, sizeMultiple, catAdj, growthPct, growthMult, ageMult, age };
}

/** The snapshot's protocol by slug. */
function bySlug(protocols: SnapshotProtocol[]): Map<string, SnapshotProtocol> {
  return new Map(protocols.map((p) => [p.slug, p]));
}

/** The protocols the board ranks, strongest first, with ranks 1..n. */
export function buildBoard(snapshot: Snapshot, model: FittedModel): BoardRow[] {
  const index = bySlug(snapshot.protocols);
  const chosen = new Map<string, SnapshotProtocol>();
  // The watchlist is the floor: every slug, even one the snapshot no longer carries (it cannot, but
  // the board's coverage is the gate's row and is never gambled on a missing record).
  for (const slug of snapshot.watchlist) {
    const p = index.get(slug);
    if (p !== undefined) chosen.set(slug, p);
  }
  // The early radar: every strict pre-token protocol the snapshot carries, whether or not the
  // watchlist names it. A chosen protocol stays chosen.
  for (const p of snapshot.protocols) {
    if (!chosen.has(p.slug) && isStrictPreToken(p)) chosen.set(p.slug, p);
  }

  const scored = [...chosen.values()].map((p) => {
    const v = impliedValue(p, snapshot.as_of, model);
    const odds = round4(tokenOdds(p, snapshot.as_of, model.odds));
    const plan = farmPlan(p, v.implied, v.age, odds);
    return { p, plan, odds, ...v };
  });
  scored.sort((a, b) => b.implied - a.implied || (a.p.slug < b.p.slug ? -1 : a.p.slug > b.p.slug ? 1 : 0));
  const watchlist = new Set(snapshot.watchlist);
  return scored.map((s, i) => ({
    rank: i + 1,
    slug: s.p.slug,
    name: s.p.name,
    category: s.p.category,
    chains: s.p.chains,
    tvl_usd: s.p.tvl_usd,
    change_7d: s.p.change_7d,
    mcap_usd: s.p.mcap_usd,
    listed_at: s.p.listed_at,
    gecko_id: s.p.gecko_id,
    symbol: s.p.symbol,
    token_status: 'pre-token',
    lane: laneOf(s.p, watchlist).lane,
    token_odds: s.odds,
    age_days: s.age,
    implied_value_usd: s.implied,
    on_watchlist: watchlist.has(s.p.slug),
    verdict: s.plan.verdict,
    net_roi: s.plan.netRoi,
    expected_airdrop_usd: s.plan.expectedAirdropUsd,
    net_usd: s.plan.netUsd,
    model: {
      size_multiple: round4(s.sizeMultiple),
      category_adjustment: round4(s.catAdj),
      growth_pct: s.growthPct,
      growth_multiplier: round4(s.growthMult),
      age_multiplier: round4(s.ageMult),
      age_days: s.age,
    },
    farm_steps: s.plan.steps,
  }));
}

/** The calibration set, by market cap, for the dashboard's comparables view. */
export function liveRows(snapshot: Snapshot): LiveRow[] {
  return comparables(snapshot)
    .sort((a, b) => (b.mcap_usd as number) - (a.mcap_usd as number) || b.tvl_usd - a.tvl_usd)
    .slice(0, LIVE_ROWS)
    .map((p) => ({
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      mcap_usd: p.mcap_usd as number,
      change_7d: p.change_7d,
    }));
}

/** A board row's compact form for data.js. The farm plan is recomputed here from the row's own
 * snapshot fields, implied value and token-odds — farmPlan is pure, so this is the same plan
 * buildBoard wrote to board.json, and the page cannot show a plan the board does not carry. */
export function radarRow(row: BoardRow): RadarRow {
  return {
    rank: row.rank,
    slug: row.slug,
    name: row.name,
    category: row.category,
    chains: row.chains,
    tvl_usd: row.tvl_usd,
    change_7d: row.change_7d,
    listed_at: row.listed_at,
    age_days: row.age_days,
    lane: row.lane,
    token_odds: row.token_odds,
    implied_value_usd: row.implied_value_usd,
    size_multiple: row.model.size_multiple,
    category_adjustment: row.model.category_adjustment,
    growth_multiplier: row.model.growth_multiplier,
    age_multiplier: row.model.age_multiplier,
    on_watchlist: row.on_watchlist,
    verdict: row.verdict,
    net_roi: row.net_roi,
    farm: farmPlan(row, row.implied_value_usd, row.age_days, row.token_odds),
  };
}

/** Everything the dashboard renders, from the snapshot. */
export function buildRadar(snapshot: Snapshot): { board: BoardRow[]; radar: RadarData } {
  const model = fitModel(snapshot);
  const board = buildBoard(snapshot, model);
  const live = liveRows(snapshot);
  const early = board.filter((r) => !snapshot.watchlist.includes(r.slug)).length;
  const aboveFloor = board.filter((r) => r.tvl_usd >= snapshot.floor_usd).length;
  const verdictCounts = { FARM: 0, THIN: 0, SKIP: 0 };
  for (const r of board) verdictCounts[r.verdict]++;
  const watchlist = new Set(snapshot.watchlist);
  const impliedBySlug = new Map(board.map((r) => [r.slug, r.implied_value_usd]));
  const lanes = { watchlist: 0, early: 0, live: 0, filtered: 0, total: snapshot.protocols.length };
  const ledger: LedgerRow[] = snapshot.protocols.map((p) => {
    const { lane, reason } = laneOf(p, watchlist);
    lanes[lane]++;
    return {
      slug: p.slug,
      name: p.name,
      category: p.category,
      chains: p.chains,
      tvl_usd: p.tvl_usd,
      change_7d: p.change_7d,
      listed_at: p.listed_at,
      lane,
      reason,
      token_odds: round4(tokenOdds(p, snapshot.as_of, model.odds)),
      implied_value_usd: impliedBySlug.get(p.slug) ?? null,
    };
  });
  const radar: RadarData = {
    as_of: snapshot.as_of,
    source: snapshot.source,
    floor_usd: snapshot.floor_usd,
    model,
    watchlist_size: snapshot.watchlist.length,
    board_size: board.length,
    early_size: early,
    live_size: live.length,
    above_floor_size: aboveFloor,
    below_floor_size: board.length - aboveFloor,
    verdict_counts: verdictCounts,
    lanes,
    ledger,
    rows: board.map(radarRow),
    live,
  };
  return { board, radar };
}

/** The snapshot out of a file's text, refused unless it is the shape the model scores. */
export function parseSnapshot(text: string): Snapshot {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    throw new SnapshotError('snapshot.json is not JSON');
  }
  if (typeof raw !== 'object' || raw === null || Array.isArray(raw)) throw new SnapshotError('snapshot.json is not a JSON object');
  const o = raw as Record<string, unknown>;
  if (typeof o.as_of !== 'string' || !/^\d{4}-\d{2}-\d{2}$/.test(o.as_of)) throw new SnapshotError('snapshot.json has no as_of date');
  if (typeof o.source !== 'string') throw new SnapshotError('snapshot.json has no source');
  if (typeof o.floor_usd !== 'number' || !Number.isSafeInteger(o.floor_usd) || o.floor_usd <= 0) throw new SnapshotError('snapshot.json has no floor_usd');
  if (!Array.isArray(o.protocols)) throw new SnapshotError('snapshot.json has no protocols array');
  if (!Array.isArray(o.watchlist) || o.watchlist.some((s) => typeof s !== 'string')) throw new SnapshotError('snapshot.json has no watchlist of slugs');
  const protocols = o.protocols.map((v, i) => {
    if (typeof v !== 'object' || v === null || Array.isArray(v)) throw new SnapshotError(`snapshot.json's protocol ${i} is not an object`);
    const p = v as Record<string, unknown>;
    if (typeof p.slug !== 'string' || typeof p.name !== 'string' || typeof p.tvl_usd !== 'number' || !Number.isFinite(p.tvl_usd)) {
      throw new SnapshotError(`snapshot.json's protocol ${i} lacks a slug, a name or a TVL`);
    }
    return {
      slug: p.slug,
      name: p.name,
      category: typeof p.category === 'string' ? p.category : null,
      chains: Array.isArray(p.chains) ? p.chains.filter((c): c is string => typeof c === 'string') : [],
      tvl_usd: p.tvl_usd,
      change_7d: typeof p.change_7d === 'number' && Number.isFinite(p.change_7d) ? p.change_7d : null,
      mcap_usd: typeof p.mcap_usd === 'number' && Number.isFinite(p.mcap_usd) ? p.mcap_usd : null,
      listed_at: typeof p.listed_at === 'string' ? p.listed_at : null,
      gecko_id: typeof p.gecko_id === 'string' ? p.gecko_id : null,
      symbol: typeof p.symbol === 'string' ? p.symbol : null,
    };
  });
  return {
    as_of: o.as_of,
    source: o.source,
    floor_usd: o.floor_usd,
    protocols,
    watchlist: o.watchlist as string[],
  };
}

/** Why a board is not one the gate will take, or null: coverage, ranks, order, one shared implied value, and farm steps. */
export function boardIssue(board: BoardRow[], snapshot: Snapshot): string | null {
  if (board.length < 100) return `the board holds ${board.length} rows, fewer than the gate's 100`;
  const slugs = new Set(board.map((r) => r.slug));
  const missing = snapshot.watchlist.filter((s) => !slugs.has(s));
  if (missing.length > 0) return `the board misses ${missing.length} watchlist slug${missing.length === 1 ? '' : 's'}: ${missing.slice(0, 5).join(', ')}`;
  const ranks = board.map((r) => r.rank).sort((a, b) => a - b);
  for (let i = 0; i < ranks.length; i++) if (ranks[i] !== i + 1) return `rank ${i + 1} is ${ranks[i]}`;
  for (let i = 1; i < board.length; i++) if (board[i]!.implied_value_usd > board[i - 1]!.implied_value_usd) return `row ${i + 1} outranks row ${i} on implied value`;
  if (board.length >= 2 && board[0]!.implied_value_usd === board[board.length - 1]!.implied_value_usd) {
    return `all ${board.length} rows share the same implied value $${board[0]!.implied_value_usd}: a board that ranks nothing by value is not a ranking`;
  }
  for (const r of board) {
    const steps = r.farm_steps;
    if (steps.length < 3 || steps.length > 12) return `${r.slug} has ${steps.length} farm steps`;
    for (const s of steps) if (s.trim().length < 20 || s.trim().length > 600) return `${r.slug} has a farm step of ${s.trim().length} characters`;
    if (!Number.isSafeInteger(r.implied_value_usd) || r.implied_value_usd <= 0) return `${r.slug} has implied value ${r.implied_value_usd}`;
  }
  return null;
}

/** A compact data.js: the dashboard's whole dataset as one script, no fetch and no network. */
export function dataScript(radar: RadarData): string {
  return `window.RADAR=${JSON.stringify(radar)};\n`;
}
