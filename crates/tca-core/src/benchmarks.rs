//! Institutional execution benchmarks (Arrival, Full-Day VWAP, Interval-VWAP, TWAP, PWP, MOC),
//! SEC Rule 605 effective/realized spreads, post-trade markouts/reversion, and venue toxicity analytics.
//!
//! Sign convention:
//! - Slippage & effective spread: positive = cost to trader; negative = price improvement.
//! - Adverse selection markout `MO(dt) = s * (mid(t + dt) - mid(t)) / mid(t) * 10_000`:
//!   positive = price moved against liquidity provider / in direction of our order (information leakage
//!   or permanent impact); negative = mean-reverting bounce.
//! - Realized spread `RS(dt) = 2 * s * (exec_price - mid(t + dt)) / mid(t) * 10_000`:
//!   satisfies exact SEC Rule 605 identity `Effective Spread == Realized Spread(dt) + 2 * Markout(dt)`.

use std::collections::BTreeMap;

use crate::types::{ChildFill, MarketBar, ParentOrder, Side, TcaError};

/// Complete benchmark slippage report for a parent order against market tape.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchmarkSlippageReport {
    pub order_id: String,
    pub side: Side,
    pub filled_qty: f64,
    pub exec_vwap: f64,

    // --- Benchmark Prices ---
    pub arrival_price: f64,
    pub full_day_vwap: f64,
    pub interval_vwap: f64,
    pub twap: f64,
    pub pwp_price: f64,
    pub pwp_participation_rate: f64,
    pub moc_price: f64,

    // --- Signed Slippage (bps; positive = cost, negative = outperformance) ---
    pub arrival_slippage_bps: f64,
    pub full_day_vwap_slippage_bps: f64,
    pub interval_vwap_slippage_bps: f64,
    pub twap_slippage_bps: f64,
    pub pwp_slippage_bps: f64,
    pub moc_slippage_bps: f64,

    // --- SEC Rule 605 Spread Quality ---
    /// Volume-weighted effective spread (bps): `2 * s * (p_i - mid_i) / mid_i * 10_000`.
    pub effective_spread_bps: f64,
    /// Volume-weighted quoted spread (bps): `spread_i / mid_i * 10_000`.
    pub quoted_spread_bps: f64,
    /// Effective-to-quoted spread ratio (`E/Q`; `< 1.0` denotes price improvement).
    pub effective_to_quoted_ratio: f64,
    /// Fraction of filled shares executed with strictly better price than quoted side (`s*(p - mid) < 0.5*spread`).
    pub price_improvement_share_rate: f64,
    /// Realized order participation rate during `[arrival_time_s, end_time_s]`.
    pub realized_pov: f64,
}

/// Post-trade markout & reversion analytics at a single lookahead horizon `horizon_s`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizonMarkout {
    pub horizon_s: f64,
    /// Volume-weighted markout across child fills (bps): `s * (mid(t_i + dt) - mid_i) / mid_i * 10_000`.
    pub markout_bps: f64,
    /// Volume-weighted realized spread across child fills (bps): `2 * s * (p_i - mid(t_i + dt)) / mid_i * 10_000`.
    pub realized_spread_bps: f64,
    /// SEC Rule 605 identity residual `|effective_spread_bps - (realized_spread_bps + 2 * markout_bps)|`.
    pub spread_identity_residual: f64,
    /// Post-completion price reversion from `end_time_s` to `end_time_s + dt` (bps, positive = temporary impact reverted).
    pub post_trade_reversion_bps: f64,
    /// Midpoint at `end_time_s + dt`.
    pub post_trade_mid: f64,
}

/// Post-trade reversion summary across multiple lookahead horizons.
#[derive(Debug, Clone, PartialEq)]
pub struct PostTradeReversionReport {
    pub order_id: String,
    pub side: Side,
    pub effective_spread_bps: f64,
    /// Signed price move during order execution: `s * (mid(end) - arrival_price) / arrival_price * 10_000`.
    pub intra_order_impact_bps: f64,
    pub horizons: Vec<HorizonMarkout>,
}

/// Per-venue execution quality and toxicity analytics.
#[derive(Debug, Clone, PartialEq)]
pub struct VenueToxicityMetrics {
    pub venue: String,
    pub fill_count: usize,
    pub filled_qty: f64,
    pub executed_notional: f64,
    /// Share of total executed volume across all venues (`[0, 1]`).
    pub volume_share: f64,
    pub avg_fill_size: f64,
    pub effective_spread_bps: f64,
    pub quoted_spread_bps: f64,
    pub effective_to_quoted_ratio: f64,
    /// Short-horizon adverse selection markout (bps, at `short_horizon_s`).
    pub short_markout_bps: f64,
    /// Long-horizon drift markout (bps, at `long_horizon_s`).
    pub long_markout_bps: f64,
    /// Realized spread at `short_horizon_s` (bps).
    pub short_realized_spread_bps: f64,
    /// Explicit fee/rebate in bps of executed notional (negative = net rebate).
    pub fee_bps: f64,
    /// Commission in bps of executed notional.
    pub commission_bps: f64,
    /// Net all-in execution cost: `0.5 * effective_spread_bps + fee_bps + commission_bps`.
    pub all_in_cost_bps: f64,
    /// Toxicity index: `short_markout_bps / max(0.5 * quoted_spread_bps, 0.25)`.
    /// Higher positive values indicate elevated information leakage / adverse selection after fills.
    pub toxicity_score: f64,
}

/// Validates that market bars are non-empty and sorted by `timestamp_s`.
fn validate_bars(bars: &[MarketBar]) -> Result<(), TcaError> {
    if bars.is_empty() {
        return Err(TcaError::InvalidInput("market bars must not be empty".into()));
    }
    bars[0].validate()?;
    for i in 1..bars.len() {
        bars[i].validate()?;
        if bars[i].timestamp_s < bars[i - 1].timestamp_s {
            return Err(TcaError::InvalidInput(
                "market bars must be sorted in non-decreasing timestamp_s order".into(),
            ));
        }
    }
    Ok(())
}

/// Looks up the prevailing market midpoint at timestamp `t` using step-hold (last observation carried
/// forward, LOCF) binary search over sorted `bars`. If `t` precedes `bars[0]`, returns `bars[0].mid`.
#[inline]
pub fn lookup_mid_at(bars: &[MarketBar], t: f64) -> f64 {
    debug_assert!(!bars.is_empty());
    let idx = bars.partition_point(|b| b.timestamp_s <= t);
    if idx == 0 {
        bars[0].mid
    } else {
        bars[idx - 1].mid
    }
}

/// Computes Full-Day VWAP across all bars.
pub fn compute_vwap(bars: &[MarketBar]) -> Result<f64, TcaError> {
    validate_bars(bars)?;
    compute_vwap_unchecked(bars)
}

fn compute_vwap_unchecked(bars: &[MarketBar]) -> Result<f64, TcaError> {
    let mut pv = 0.0;
    let mut vol = 0.0;
    for b in bars {
        pv += b.price * b.volume;
        vol += b.volume;
    }
    if vol <= 0.0 {
        return Err(TcaError::InvalidInput("total market volume must be > 0 for VWAP".into()));
    }
    Ok(pv / vol)
}

/// Computes Interval-VWAP across bars with `start_s <= timestamp_s <= end_s`.
pub fn compute_interval_vwap(bars: &[MarketBar], start_s: f64, end_s: f64) -> Result<f64, TcaError> {
    validate_bars(bars)?;
    compute_interval_vwap_unchecked(bars, start_s, end_s)
}

fn compute_interval_vwap_unchecked(bars: &[MarketBar], start_s: f64, end_s: f64) -> Result<f64, TcaError> {
    if end_s < start_s {
        return Err(TcaError::InvalidInput("end_s must be >= start_s".into()));
    }
    let start_idx = bars.partition_point(|b| b.timestamp_s < start_s);
    let end_idx = bars.partition_point(|b| b.timestamp_s <= end_s);
    let mut pv = 0.0;
    let mut vol = 0.0;
    for b in &bars[start_idx..end_idx] {
        pv += b.price * b.volume;
        vol += b.volume;
    }
    if vol <= 0.0 {
        return Err(TcaError::InvalidInput(
            "no market volume within interval [start_s, end_s]".into(),
        ));
    }
    Ok(pv / vol)
}

/// Computes time-weighted average price (TWAP) over `[start_s, end_s]`.
///
/// Uses exact duration weighting across bars inside `[start_s, end_s]` when timestamps span positive
/// duration, and falls back to equal-weighted average if only one bar falls in the interval.
pub fn compute_twap(bars: &[MarketBar], start_s: f64, end_s: f64) -> Result<f64, TcaError> {
    validate_bars(bars)?;
    compute_twap_unchecked(bars, start_s, end_s)
}

fn compute_twap_unchecked(bars: &[MarketBar], start_s: f64, end_s: f64) -> Result<f64, TcaError> {
    if end_s < start_s {
        return Err(TcaError::InvalidInput("end_s must be >= start_s".into()));
    }
    let start_idx = bars.partition_point(|b| b.timestamp_s < start_s);
    let end_idx = bars.partition_point(|b| b.timestamp_s <= end_s);
    let slice = &bars[start_idx..end_idx];
    if slice.is_empty() {
        return Err(TcaError::InvalidInput(
            "no market bars within interval [start_s, end_s]".into(),
        ));
    }
    if slice.len() == 1 {
        return Ok(slice[0].price);
    }

    let mut weighted_sum = 0.0;
    let mut total_dt = 0.0;
    for i in 0..slice.len() {
        let dt = if i + 1 < slice.len() {
            slice[i + 1].timestamp_s - slice[i].timestamp_s
        } else {
            (end_s - slice[i].timestamp_s).max(slice[i].timestamp_s - slice[i - 1].timestamp_s)
        };
        if dt > 0.0 {
            weighted_sum += slice[i].price * dt;
            total_dt += dt;
        }
    }
    if total_dt > 0.0 {
        Ok(weighted_sum / total_dt)
    } else {
        Ok(slice.iter().map(|b| b.price).sum::<f64>() / (slice.len() as f64))
    }
}

/// Computes Participation-Weighted Price (`PWP(rate)`) starting at `arrival_time_s`.
///
/// Accumulates market volume from `arrival_time_s` forward until cumulative volume reaches
/// `order_qty / participation_rate` (linearly pro-rating the boundary bar for exact continuity).
/// If remaining market volume after `arrival_time_s` is smaller than `order_qty / participation_rate`,
/// uses all available volume from `arrival_time_s` through the end of the tape.
pub fn compute_pwp(
    bars: &[MarketBar],
    arrival_time_s: f64,
    order_qty: f64,
    participation_rate: f64,
) -> Result<f64, TcaError> {
    validate_bars(bars)?;
    compute_pwp_unchecked(bars, arrival_time_s, order_qty, participation_rate)
}

fn compute_pwp_unchecked(
    bars: &[MarketBar],
    arrival_time_s: f64,
    order_qty: f64,
    participation_rate: f64,
) -> Result<f64, TcaError> {
    if !order_qty.is_finite() || order_qty <= 0.0 {
        return Err(TcaError::InvalidInput("order_qty must be > 0".into()));
    }
    if !participation_rate.is_finite() || participation_rate <= 0.0 || participation_rate > 1.0 {
        return Err(TcaError::InvalidInput(
            "participation_rate must be in (0, 1]".into(),
        ));
    }

    let start_idx = bars.partition_point(|b| b.timestamp_s < arrival_time_s);
    let target_mkt_vol = order_qty / participation_rate;
    let mut rem = target_mkt_vol;
    let mut pv = 0.0;
    let mut acc_vol = 0.0;

    for b in &bars[start_idx..] {
        if b.volume <= 0.0 {
            continue;
        }
        let take = b.volume.min(rem);
        pv += b.price * take;
        acc_vol += take;
        rem -= take;
        if rem <= 1e-12 {
            break;
        }
    }

    if acc_vol <= 0.0 {
        return Err(TcaError::InvalidInput(
            "no market volume available at or after arrival_time_s for PWP".into(),
        ));
    }
    Ok(pv / acc_vol)
}

/// Computes all six institutional execution benchmarks (Arrival, Full-Day VWAP, Interval-VWAP,
/// TWAP, PWP, MOC) and SEC Rule 605 spread metrics for a parent order and its fills.
pub fn compute_benchmark_slippage(
    order: &ParentOrder,
    fills: &[ChildFill],
    bars: &[MarketBar],
    pwp_participation_rate: f64,
) -> Result<BenchmarkSlippageReport, TcaError> {
    order.validate()?;
    validate_bars(bars)?;
    if fills.is_empty() {
        return Err(TcaError::InvalidInput(
            "fills must not be empty for benchmark slippage".into(),
        ));
    }

    let s = order.side.sign();
    let mut filled_qty = 0.0;
    let mut exec_notional = 0.0;
    let mut eff_spread_num = 0.0;
    let mut q_spread_num = 0.0;
    let mut pi_shares = 0.0;

    for f in fills {
        f.validate()?;
        filled_qty += f.qty;
        exec_notional += f.qty * f.price;
        let eff_bps = 2.0 * s * (f.price - f.mid_at_fill) / f.mid_at_fill * 10_000.0;
        let q_bps = f.spread_at_fill / f.mid_at_fill * 10_000.0;
        eff_spread_num += f.qty * eff_bps;
        q_spread_num += f.qty * q_bps;
        if f.spread_at_fill > 0.0 && s * (f.price - f.mid_at_fill) < 0.5 * f.spread_at_fill - 1e-12 {
            pi_shares += f.qty;
        }
    }

    let exec_vwap = exec_notional / filled_qty;
    let full_day_vwap = compute_vwap_unchecked(bars)?;
    let interval_vwap = compute_interval_vwap_unchecked(bars, order.arrival_time_s, order.end_time_s)?;
    let twap = compute_twap_unchecked(bars, order.arrival_time_s, order.end_time_s)?;
    let pwp_price = compute_pwp_unchecked(bars, order.arrival_time_s, filled_qty, pwp_participation_rate)?;
    let moc_price = bars.last().unwrap().price;

    let start_idx = bars.partition_point(|b| b.timestamp_s < order.arrival_time_s);
    let end_idx = bars.partition_point(|b| b.timestamp_s <= order.end_time_s);
    let interval_vol: f64 = bars[start_idx..end_idx].iter().map(|b| b.volume).sum();
    let realized_pov = if interval_vol > 0.0 {
        (filled_qty / interval_vol).min(1.0)
    } else {
        0.0
    };

    let effective_spread_bps = eff_spread_num / filled_qty;
    let quoted_spread_bps = q_spread_num / filled_qty;
    let effective_to_quoted_ratio = if quoted_spread_bps > 1e-12 {
        effective_spread_bps / quoted_spread_bps
    } else {
        0.0
    };

    Ok(BenchmarkSlippageReport {
        order_id: order.order_id.clone(),
        side: order.side,
        filled_qty,
        exec_vwap,
        arrival_price: order.arrival_price,
        full_day_vwap,
        interval_vwap,
        twap,
        pwp_price,
        pwp_participation_rate,
        moc_price,
        arrival_slippage_bps: order.side.slippage_bps(exec_vwap, order.arrival_price),
        full_day_vwap_slippage_bps: order.side.slippage_bps(exec_vwap, full_day_vwap),
        interval_vwap_slippage_bps: order.side.slippage_bps(exec_vwap, interval_vwap),
        twap_slippage_bps: order.side.slippage_bps(exec_vwap, twap),
        pwp_slippage_bps: order.side.slippage_bps(exec_vwap, pwp_price),
        moc_slippage_bps: order.side.slippage_bps(exec_vwap, moc_price),
        effective_spread_bps,
        quoted_spread_bps,
        effective_to_quoted_ratio,
        price_improvement_share_rate: pi_shares / filled_qty,
        realized_pov,
    })
}

/// Computes multi-horizon post-trade markouts, realized spreads, SEC Rule 605 spread identity checks,
/// and post-completion price reversion curves.
pub fn compute_post_trade_reversion(
    order: &ParentOrder,
    fills: &[ChildFill],
    bars: &[MarketBar],
    horizons_s: &[f64],
) -> Result<PostTradeReversionReport, TcaError> {
    order.validate()?;
    validate_bars(bars)?;
    if fills.is_empty() {
        return Err(TcaError::InvalidInput("fills must not be empty".into()));
    }
    if horizons_s.is_empty() {
        return Err(TcaError::InvalidInput("horizons_s must not be empty".into()));
    }

    let s = order.side.sign();
    let mut total_qty = 0.0;
    let mut eff_spread_num = 0.0;
    for f in fills {
        f.validate()?;
        total_qty += f.qty;
        eff_spread_num += f.qty * (2.0 * s * (f.price - f.mid_at_fill) / f.mid_at_fill * 10_000.0);
    }
    let effective_spread_bps = eff_spread_num / total_qty;
    let end_mid = lookup_mid_at(bars, order.end_time_s);
    let intra_order_impact_bps = 10_000.0 * s * (end_mid - order.arrival_price) / order.arrival_price;

    let mut horizons = Vec::with_capacity(horizons_s.len());
    for &dt in horizons_s {
        if !dt.is_finite() || dt < 0.0 {
            return Err(TcaError::InvalidInput("horizons_s must be finite >= 0".into()));
        }
        let mut mo_num = 0.0;
        let mut rs_num = 0.0;
        for f in fills {
            let fut_mid = lookup_mid_at(bars, f.timestamp_s + dt);
            let mo = 10_000.0 * s * (fut_mid - f.mid_at_fill) / f.mid_at_fill;
            let rs = 20_000.0 * s * (f.price - fut_mid) / f.mid_at_fill;
            mo_num += f.qty * mo;
            rs_num += f.qty * rs;
        }
        let markout_bps = mo_num / total_qty;
        let realized_spread_bps = rs_num / total_qty;
        let spread_identity_residual =
            (effective_spread_bps - (realized_spread_bps + 2.0 * markout_bps)).abs();

        let post_mid = lookup_mid_at(bars, order.end_time_s + dt);
        // Reversion is positive when the market moves back toward arrival after execution completes
        let post_trade_reversion_bps = -10_000.0 * s * (post_mid - end_mid) / end_mid;

        horizons.push(HorizonMarkout {
            horizon_s: dt,
            markout_bps,
            realized_spread_bps,
            spread_identity_residual,
            post_trade_reversion_bps,
            post_trade_mid: post_mid,
        });
    }

    Ok(PostTradeReversionReport {
        order_id: order.order_id.clone(),
        side: order.side,
        effective_spread_bps,
        intra_order_impact_bps,
        horizons,
    })
}

/// Computes per-venue execution quality, multi-horizon adverse selection markouts, and toxicity scores.
///
/// Each entry in `tagged_fills` pairs a `Side` with a `ChildFill` so multi-order institutional blotters
/// with mixed buy and sell orders can be aggregated across venues in one pass.
pub fn compute_venue_toxicity(
    tagged_fills: &[(Side, ChildFill)],
    bars: &[MarketBar],
    short_horizon_s: f64,
    long_horizon_s: f64,
) -> Result<Vec<VenueToxicityMetrics>, TcaError> {
    validate_bars(bars)?;
    if tagged_fills.is_empty() {
        return Err(TcaError::InvalidInput("tagged_fills must not be empty".into()));
    }
    if !short_horizon_s.is_finite()
        || short_horizon_s < 0.0
        || !long_horizon_s.is_finite()
        || long_horizon_s < short_horizon_s
    {
        return Err(TcaError::InvalidInput(
            "require 0 <= short_horizon_s <= long_horizon_s".into(),
        ));
    }

    #[derive(Default)]
    struct Acc {
        count: usize,
        qty: f64,
        notional: f64,
        eff_spread_num: f64,
        q_spread_num: f64,
        short_mo_num: f64,
        long_mo_num: f64,
        short_rs_num: f64,
        fees: f64,
        commissions: f64,
    }

    let mut by_venue: BTreeMap<String, Acc> = BTreeMap::new();
    let mut total_qty = 0.0;

    for (side, f) in tagged_fills {
        f.validate()?;
        let s = side.sign();
        let fut_short = lookup_mid_at(bars, f.timestamp_s + short_horizon_s);
        let fut_long = lookup_mid_at(bars, f.timestamp_s + long_horizon_s);

        let eff = 20_000.0 * s * (f.price - f.mid_at_fill) / f.mid_at_fill;
        let q_sp = 10_000.0 * f.spread_at_fill / f.mid_at_fill;
        let mo_s = 10_000.0 * s * (fut_short - f.mid_at_fill) / f.mid_at_fill;
        let mo_l = 10_000.0 * s * (fut_long - f.mid_at_fill) / f.mid_at_fill;
        let rs_s = 20_000.0 * s * (f.price - fut_short) / f.mid_at_fill;

        let entry = by_venue.entry(f.venue.clone()).or_default();
        entry.count += 1;
        entry.qty += f.qty;
        entry.notional += f.qty * f.price;
        entry.eff_spread_num += f.qty * eff;
        entry.q_spread_num += f.qty * q_sp;
        entry.short_mo_num += f.qty * mo_s;
        entry.long_mo_num += f.qty * mo_l;
        entry.short_rs_num += f.qty * rs_s;
        entry.fees += f.fee;
        entry.commissions += f.commission;
        total_qty += f.qty;
    }

    let mut out = Vec::with_capacity(by_venue.len());
    for (venue, a) in by_venue {
        let eff_bps = a.eff_spread_num / a.qty;
        let q_bps = a.q_spread_num / a.qty;
        let short_mo = a.short_mo_num / a.qty;
        let long_mo = a.long_mo_num / a.qty;
        let short_rs = a.short_rs_num / a.qty;
        let fee_bps = 10_000.0 * a.fees / a.notional;
        let commission_bps = 10_000.0 * a.commissions / a.notional;
        let all_in_cost_bps = 0.5 * eff_bps + fee_bps + commission_bps;
        let half_q = (0.5 * q_bps).max(0.25);
        let toxicity_score = short_mo / half_q;

        out.push(VenueToxicityMetrics {
            venue,
            fill_count: a.count,
            filled_qty: a.qty,
            executed_notional: a.notional,
            volume_share: a.qty / total_qty,
            avg_fill_size: a.qty / (a.count as f64),
            effective_spread_bps: eff_bps,
            quoted_spread_bps: q_bps,
            effective_to_quoted_ratio: if q_bps > 1e-12 { eff_bps / q_bps } else { 0.0 },
            short_markout_bps: short_mo,
            long_markout_bps: long_mo,
            short_realized_spread_bps: short_rs,
            fee_bps,
            commission_bps,
            all_in_cost_bps,
            toxicity_score,
        });
    }

    Ok(out)
}
