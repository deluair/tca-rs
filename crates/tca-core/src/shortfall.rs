//! Perold (1988) Implementation Shortfall decomposition across parent/child fill schedules.
//!
//! References:
//! - Perold, A. F. (1988). "The Implementation Shortfall: Paper versus Reality."
//!   *Journal of Portfolio Management*, 14(3), 4-9.
//! - Kissell, R. (2013). *The Science of Algorithmic Trading and Portfolio Management*.
//! - Wagner, W. H. & Edwards, M. (1993). "Best Execution." *Financial Analysts Journal*.
//!
//! Sign convention: positive values denote costs (adverse to trader); negative values denote
//! price improvement / savings.
//!
//! Exact four-way Perold conservation identity (in currency):
//!   Total IS = Delay Cost + Execution (Market Impact) Cost + Opportunity Cost + Explicit Costs
//! where:
//!   - Paper P&L at close: `s * X * (P_end - P_0)`
//!   - Actual P&L at close: `s * Q * (P_end - P_bar) - C_exp`
//!   - Total IS = Paper P&L - Actual P&L
//!     = `s * Q * (P_bar - P_0) + s * (X - Q) * (P_end - P_0) + C_exp`
//!   - Delay Cost         = `s * Q * (P_arr - P_0)`
//!   - Execution Cost     = `s * Q * (P_bar - P_arr)`
//!   - Opportunity Cost   = `s * (X - Q) * (P_end - P_0)`
//!   - Explicit Costs     = `sum(commission_i + fee_i)`
//!
//! Additionally decomposes:
//!   1. Execution Cost into:
//!      - Effective Half-Spread Cost = `sum(s * q_i * (p_i - mid_i))`
//!      - Intra-Horizon Price Impact / Drift = `sum(s * q_i * (mid_i - P_arr))`
//!   2. Full-Order Delay vs. Arrival-Based Opportunity Cost:
//!      - Full-Order Delay = `s * X * (P_arr - P_0)`
//!      - Arrival Opportunity = `s * (X - Q) * (P_end - P_arr)`
//!        satisfying `Full-Order Delay + Arrival Opportunity == Delay Cost + Opportunity Cost`.

use crate::types::{ChildFill, ParentOrder, Side, TcaError};

/// Complete Perold (1988) Implementation Shortfall attribution for a single parent order.
#[derive(serde::Serialize, Debug, Clone, PartialEq)]
pub struct ImplementationShortfall {
    pub order_id: String,
    pub side: Side,
    pub target_qty: f64,
    pub filled_qty: f64,
    pub unfilled_qty: f64,
    pub fill_rate: f64,
    pub decision_notional: f64,
    pub executed_notional: f64,
    /// Volume-weighted average execution price (`None` if `filled_qty == 0`).
    pub vwap_exec: Option<f64>,

    // --- Paper vs Actual P&L at horizon close ---
    pub paper_pnl: f64,
    pub actual_pnl: f64,

    // --- Exact 4-way Perold decomposition (currency) ---
    pub delay_cost: f64,
    pub execution_cost: f64,
    pub opportunity_cost: f64,
    pub explicit_cost: f64,
    pub commissions: f64,
    pub fees: f64,
    pub total_shortfall: f64,

    // --- Sub-decompositions (currency) ---
    /// `sum(s * q_i * (p_i - mid_i))`
    pub spread_cost: f64,
    /// `sum(s * q_i * (mid_i - P_arr))`
    pub market_impact_drift: f64,
    /// `s * X * (P_arr - P_0)` (full target order delay)
    pub full_order_delay_cost: f64,
    /// `s * (X - Q) * (P_end - P_arr)` (opportunity cost measured from arrival price)
    pub arrival_opportunity_cost: f64,

    // --- Basis points of decision notional (`10_000 * cost / (X * P_0)`) ---
    pub delay_bps: f64,
    pub execution_bps: f64,
    pub spread_bps: f64,
    pub market_impact_drift_bps: f64,
    pub opportunity_bps: f64,
    pub explicit_bps: f64,
    pub total_shortfall_bps: f64,

    /// Conservation residual `|total_shortfall - (delay + execution + opportunity + explicit)|`.
    pub conservation_residual: f64,
}

/// Computes exact Perold (1988) Implementation Shortfall attribution for a parent order and its child fills.
///
/// Allows zero fills (pure opportunity cost) and partial fills (`0 <= sum(q_i) <= target_qty`).
/// Overfills (`sum(q_i) > target_qty * (1 + 1e-9)`) are rejected as invalid input.
pub fn compute_implementation_shortfall(
    order: &ParentOrder,
    fills: &[ChildFill],
) -> Result<ImplementationShortfall, TcaError> {
    order.validate()?;

    let s = order.side.sign();
    let x = order.target_qty;
    let p0 = order.decision_price;
    let p_arr = order.arrival_price;
    let p_end = order.close_price;
    let dec_notional = x * p0;

    let mut q = 0.0_f64;
    let mut exec_notional = 0.0_f64;
    let mut commissions = 0.0_f64;
    let mut fees = 0.0_f64;
    let mut spread_cost = 0.0_f64;
    let mut impact_drift = 0.0_f64;

    for fill in fills {
        order.check_fill(fill, q + fill.qty)?;
        q += fill.qty;
        exec_notional += fill.qty * fill.price;
        commissions += fill.commission;
        fees += fill.fee;
        spread_cost += s * fill.qty * (fill.price - fill.mid_at_fill);
        impact_drift += s * fill.qty * (fill.mid_at_fill - p_arr);
    }

    let unfilled = (x - q).max(0.0);
    let fill_rate = (q / x).min(1.0);
    let vwap_exec = if q > 0.0 {
        Some(exec_notional / q)
    } else {
        None
    };
    let explicit_cost = commissions + fees;

    let paper_pnl = s * x * (p_end - p0);
    let actual_pnl = if let Some(p_bar) = vwap_exec {
        s * q * (p_end - p_bar) - explicit_cost
    } else {
        -explicit_cost
    };

    let delay_cost = s * q * (p_arr - p0);
    let execution_cost = if let Some(p_bar) = vwap_exec {
        s * q * (p_bar - p_arr)
    } else {
        0.0
    };
    let opportunity_cost = s * unfilled * (p_end - p0);
    let total_shortfall = paper_pnl - actual_pnl;

    let full_order_delay_cost = s * x * (p_arr - p0);
    let arrival_opportunity_cost = s * unfilled * (p_end - p_arr);

    let bps_scale = 10_000.0 / dec_notional;
    let sum_4way = delay_cost + execution_cost + opportunity_cost + explicit_cost;
    let conservation_residual = (total_shortfall - sum_4way).abs();

    if ![
        bps_scale,
        dec_notional,
        exec_notional,
        spread_cost,
        impact_drift,
        total_shortfall,
        conservation_residual,
        total_shortfall * bps_scale,
    ]
    .iter()
    .all(|x| x.is_finite())
    {
        return Err(TcaError::NumericalError("shortfall overflow".into()));
    }
    Ok(ImplementationShortfall {
        order_id: order.order_id.clone(),
        side: order.side,
        target_qty: x,
        filled_qty: q,
        unfilled_qty: unfilled,
        fill_rate,
        decision_notional: dec_notional,
        executed_notional: exec_notional,
        vwap_exec,
        paper_pnl,
        actual_pnl,
        delay_cost,
        execution_cost,
        opportunity_cost,
        explicit_cost,
        commissions,
        fees,
        total_shortfall,
        spread_cost,
        market_impact_drift: impact_drift,
        full_order_delay_cost,
        arrival_opportunity_cost,
        delay_bps: delay_cost * bps_scale,
        execution_bps: execution_cost * bps_scale,
        spread_bps: spread_cost * bps_scale,
        market_impact_drift_bps: impact_drift * bps_scale,
        opportunity_bps: opportunity_cost * bps_scale,
        explicit_bps: explicit_cost * bps_scale,
        total_shortfall_bps: total_shortfall * bps_scale,
        conservation_residual,
    })
}

/// Portfolio-level notional-weighted Implementation Shortfall attribution across multiple parent orders.
#[derive(serde::Serialize, Debug, Clone, PartialEq)]
pub struct PortfolioShortfallSummary {
    pub order_count: usize,
    pub buy_order_count: usize,
    pub sell_order_count: usize,
    pub total_decision_notional: f64,
    pub total_executed_notional: f64,
    /// Notional-weighted average fill rate (`sum(filled_qty * P_0) / sum(X * P_0)`).
    pub notional_fill_rate: f64,
    pub delay_cost: f64,
    pub execution_cost: f64,
    pub spread_cost: f64,
    pub market_impact_drift: f64,
    pub opportunity_cost: f64,
    pub explicit_cost: f64,
    pub total_shortfall: f64,
    pub delay_bps: f64,
    pub execution_bps: f64,
    pub spread_bps: f64,
    pub market_impact_drift_bps: f64,
    pub opportunity_bps: f64,
    pub explicit_bps: f64,
    pub total_shortfall_bps: f64,
    pub buy_shortfall_bps: f64,
    pub sell_shortfall_bps: f64,
    pub max_conservation_residual: f64,
}

/// Aggregates individual parent-order Implementation Shortfall reports into a portfolio-level summary.
pub fn aggregate_portfolio_shortfall(
    orders: &[ImplementationShortfall],
) -> Result<PortfolioShortfallSummary, TcaError> {
    if orders.is_empty() {
        return Err(TcaError::InvalidInput(
            "cannot aggregate empty implementation shortfall slice".into(),
        ));
    }

    let mut total_dec_notional = 0.0;
    let mut total_exec_notional = 0.0;
    let mut filled_dec_notional = 0.0;
    let mut delay_cost = 0.0;
    let mut execution_cost = 0.0;
    let mut spread_cost = 0.0;
    let mut market_impact_drift = 0.0;
    let mut opportunity_cost = 0.0;
    let mut explicit_cost = 0.0;
    let mut total_shortfall = 0.0;

    let mut buy_count = 0usize;
    let mut sell_count = 0usize;
    let mut buy_dec_notional = 0.0;
    let mut buy_shortfall = 0.0;
    let mut sell_dec_notional = 0.0;
    let mut sell_shortfall = 0.0;
    let mut max_residual = 0.0_f64;

    for r in orders {
        total_dec_notional += r.decision_notional;
        total_exec_notional += r.executed_notional;
        filled_dec_notional += r.decision_notional * r.fill_rate;
        delay_cost += r.delay_cost;
        execution_cost += r.execution_cost;
        spread_cost += r.spread_cost;
        market_impact_drift += r.market_impact_drift;
        opportunity_cost += r.opportunity_cost;
        explicit_cost += r.explicit_cost;
        total_shortfall += r.total_shortfall;
        max_residual = max_residual.max(r.conservation_residual);

        match r.side {
            Side::Buy => {
                buy_count += 1;
                buy_dec_notional += r.decision_notional;
                buy_shortfall += r.total_shortfall;
            }
            Side::Sell => {
                sell_count += 1;
                sell_dec_notional += r.decision_notional;
                sell_shortfall += r.total_shortfall;
            }
        }
    }

    let bps = 10_000.0 / total_dec_notional;
    Ok(PortfolioShortfallSummary {
        order_count: orders.len(),
        buy_order_count: buy_count,
        sell_order_count: sell_count,
        total_decision_notional: total_dec_notional,
        total_executed_notional: total_exec_notional,
        notional_fill_rate: filled_dec_notional / total_dec_notional,
        delay_cost,
        execution_cost,
        spread_cost,
        market_impact_drift,
        opportunity_cost,
        explicit_cost,
        total_shortfall,
        delay_bps: delay_cost * bps,
        execution_bps: execution_cost * bps,
        spread_bps: spread_cost * bps,
        market_impact_drift_bps: market_impact_drift * bps,
        opportunity_bps: opportunity_cost * bps,
        explicit_bps: explicit_cost * bps,
        total_shortfall_bps: total_shortfall * bps,
        buy_shortfall_bps: if buy_dec_notional > 0.0 {
            10_000.0 * buy_shortfall / buy_dec_notional
        } else {
            0.0
        },
        sell_shortfall_bps: if sell_dec_notional > 0.0 {
            10_000.0 * sell_shortfall / sell_dec_notional
        } else {
            0.0
        },
        max_conservation_residual: max_residual,
    })
}
