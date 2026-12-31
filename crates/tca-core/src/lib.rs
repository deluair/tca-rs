//! `tca-core`: Institutional Transaction Cost Analysis (TCA), Implementation Shortfall,
//! Almgren-Chriss Optimal Execution, Nonlinear Market Impact Calibration, and Venue Toxicity.

pub mod almgren_chriss;
pub mod benchmarks;
pub mod empirical;
pub mod impact;
pub mod inference;
pub mod shortfall;
pub mod types;

pub use almgren_chriss::{
    AlmgrenChrissParams, AlmgrenChrissTrajectory, ContinuousAlmgrenChriss, FrontierPoint,
    TimeVaryingProfile, acosh_1_plus, closed_form_ev, efficient_frontier,
    efficient_frontier_logspace, solve_almgren_chriss, solve_continuous_almgren_chriss,
    solve_lambda_for_target_variance, solve_time_varying_almgren_chriss,
};
pub use benchmarks::{
    BenchmarkSlippageReport, HorizonMarkout, PostTradeReversionReport, VenueToxicityMetrics,
    compute_benchmark_slippage, compute_interval_vwap, compute_post_trade_reversion, compute_pwp,
    compute_twap, compute_venue_toxicity, compute_vwap, lookup_mid_at,
};
pub use impact::{
    CalibrationResult, DecayKernel, GatheralModel, GatheralSimulation, ImpactBreakdown,
    ImpactObservation, KissellIStarParams, ReversionDecayParams, SquareRootLawParams,
    calibrate_kissell_istar, gatheral_post_trade_reversion, kissell_istar_impact,
    separate_temp_perm_impact, simulate_gatheral_schedule, square_root_impact,
};
pub use shortfall::{
    ImplementationShortfall, PortfolioShortfallSummary, aggregate_portfolio_shortfall,
    compute_implementation_shortfall,
};
pub use types::{ChildFill, MarketBar, ParentOrder, Side, TcaError};
