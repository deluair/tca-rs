use std::fmt;

/// Trading side for parent orders and child fills.
///
/// Sign convention throughout `tca-core`:
/// - `Buy` carries sign `+1.0`: paying above benchmark is positive cost (adverse slippage).
/// - `Sell` carries sign `-1.0`: selling below benchmark is positive cost (adverse slippage).
#[derive(serde::Deserialize, serde::Serialize, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    #[serde(alias = "buy", alias = "BUY")]
    Buy,
    #[serde(alias = "sell", alias = "SELL")]
    Sell,
}

impl Side {
    /// Returns `+1.0` for `Buy`, `-1.0` for `Sell`.
    #[inline]
    pub const fn sign(self) -> f64 {
        match self {
            Side::Buy => 1.0,
            Side::Sell => -1.0,
        }
    }

    /// Signed price slippage in currency per share: `sign * (exec_price - ref_price)`.
    /// Positive means adverse cost to the trader; negative means price improvement.
    #[inline]
    pub fn signed_slippage(self, exec_price: f64, ref_price: f64) -> f64 {
        self.sign() * (exec_price - ref_price)
    }

    /// Signed slippage in basis points relative to `ref_price`.
    #[inline]
    pub fn slippage_bps(self, exec_price: f64, ref_price: f64) -> f64 {
        10_000.0 * self.sign() * (exec_price - ref_price) / ref_price
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Side::Buy => "BUY",
            Side::Sell => "SELL",
        }
    }
}

impl fmt::Display for Side {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Parent institutional order metadata and benchmark reference prices.
#[derive(serde::Deserialize, serde::Serialize, Debug, Clone, PartialEq)]
pub struct ParentOrder {
    pub order_id: String,
    pub side: Side,
    /// Target order size in shares (must be > 0).
    pub target_qty: f64,
    /// Portfolio manager decision price `P_0` (must be > 0).
    pub decision_price: f64,
    /// Prevailing mid/benchmark price at desk arrival / order release `P_arr` (must be > 0).
    pub arrival_price: f64,
    /// Market price at end of order horizon / close `P_end` used for unfilled opportunity cost (must be > 0).
    pub close_price: f64,
    /// Decision timestamp in seconds (e.g. seconds since market open or epoch).
    pub decision_time_s: f64,
    /// Desk arrival / order release timestamp in seconds.
    pub arrival_time_s: f64,
    /// End of order active horizon in seconds.
    pub end_time_s: f64,
    /// Average Daily Volume in shares (must be > 0 if used for impact modeling).
    pub adv: f64,
    /// Daily return volatility (decimal, e.g. 0.02 = 2% daily sigma).
    pub daily_volatility: f64,
}

impl ParentOrder {
    pub fn validate(&self) -> Result<(), TcaError> {
        if !self.target_qty.is_finite() || self.target_qty <= 0.0 {
            return Err(TcaError::InvalidInput(
                "target_qty must be finite and > 0".into(),
            ));
        }
        if !self.decision_price.is_finite() || self.decision_price <= 0.0 {
            return Err(TcaError::InvalidInput(
                "decision_price must be finite and > 0".into(),
            ));
        }
        if !self.arrival_price.is_finite() || self.arrival_price <= 0.0 {
            return Err(TcaError::InvalidInput(
                "arrival_price must be finite and > 0".into(),
            ));
        }
        if !self.close_price.is_finite() || self.close_price <= 0.0 {
            return Err(TcaError::InvalidInput(
                "close_price must be finite and > 0".into(),
            ));
        }
        if !self.decision_time_s.is_finite()
            || !self.arrival_time_s.is_finite()
            || !self.end_time_s.is_finite()
        {
            return Err(TcaError::InvalidInput(
                "order timestamps must be finite".into(),
            ));
        }
        if self.decision_time_s > self.arrival_time_s {
            return Err(TcaError::InvalidInput("decision after arrival".into()));
        }
        if self.end_time_s < self.arrival_time_s {
            return Err(TcaError::InvalidInput(
                "end_time_s must be >= arrival_time_s".into(),
            ));
        }
        if !self.adv.is_finite() || self.adv < 0.0 {
            return Err(TcaError::InvalidInput("adv must be finite and >= 0".into()));
        }
        if !self.daily_volatility.is_finite() || self.daily_volatility < 0.0 {
            return Err(TcaError::InvalidInput(
                "daily_volatility must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn check_fill(&self, f: &ChildFill, cumulative: f64) -> Result<(), TcaError> {
        f.validate()?;
        if !(self.arrival_time_s..=self.end_time_s).contains(&f.timestamp_s) {
            return Err(TcaError::InvalidInput("fill outside active window".into()));
        }
        if !cumulative.is_finite() || cumulative > self.target_qty * (1.0 + 1e-12) {
            return Err(TcaError::InvalidInput(
                "fills exceed parent quantity".into(),
            ));
        }
        Ok(())
    }

    /// Paper notional value at decision price: `target_qty * decision_price`.
    #[inline]
    pub fn decision_notional(&self) -> f64 {
        self.target_qty * self.decision_price
    }
}

/// Individual child execution fill belonging to a parent order.
#[derive(serde::Deserialize, serde::Serialize, Debug, Clone, PartialEq)]
pub struct ChildFill {
    /// Execution timestamp in seconds.
    pub timestamp_s: f64,
    /// Executed share quantity (must be > 0).
    pub qty: f64,
    /// Execution price (must be > 0).
    pub price: f64,
    /// Execution venue MIC or identifier (e.g. "XNAS", "XNYS", "IEXG", "DARK").
    pub venue: String,
    /// Explicit broker commission in currency.
    pub commission: f64,
    /// Exchange/clearing/regulatory fees in currency (negative for maker rebates).
    pub fee: f64,
    /// Prevailing NBBO midpoint at execution timestamp (must be > 0).
    pub mid_at_fill: f64,
    /// Prevailing NBBO quoted full spread at execution timestamp (in price units, >= 0).
    pub spread_at_fill: f64,
}

impl ChildFill {
    pub fn validate(&self) -> Result<(), TcaError> {
        if !self.timestamp_s.is_finite() {
            return Err(TcaError::InvalidInput(
                "fill timestamp_s must be finite".into(),
            ));
        }
        if !self.qty.is_finite() || self.qty <= 0.0 {
            return Err(TcaError::InvalidInput(
                "fill qty must be finite and > 0".into(),
            ));
        }
        if !self.price.is_finite() || self.price <= 0.0 {
            return Err(TcaError::InvalidInput(
                "fill price must be finite and > 0".into(),
            ));
        }
        if !self.commission.is_finite() || !self.fee.is_finite() {
            return Err(TcaError::InvalidInput(
                "fill commission and fee must be finite".into(),
            ));
        }
        if !self.mid_at_fill.is_finite() || self.mid_at_fill <= 0.0 {
            return Err(TcaError::InvalidInput(
                "fill mid_at_fill must be finite and > 0".into(),
            ));
        }
        if !self.spread_at_fill.is_finite() || self.spread_at_fill < 0.0 {
            return Err(TcaError::InvalidInput(
                "fill spread_at_fill must be finite and >= 0".into(),
            ));
        }
        Ok(())
    }
}

/// Market price/volume bar or tick for benchmark calculations and post-trade markouts.
#[derive(serde::Deserialize, serde::Serialize, Debug, Clone, Copy, PartialEq)]
pub struct MarketBar {
    /// Timestamp in seconds (monotonically non-decreasing across a series).
    pub timestamp_s: f64,
    /// Trade / VWAP price of the bar (must be > 0).
    pub price: f64,
    /// Traded volume in shares during the bar (>= 0).
    pub volume: f64,
    /// Prevailing NBBO midpoint at `timestamp_s` (must be > 0).
    pub mid: f64,
}

impl MarketBar {
    pub fn validate(&self) -> Result<(), TcaError> {
        if !self.timestamp_s.is_finite() {
            return Err(TcaError::InvalidInput(
                "bar timestamp_s must be finite".into(),
            ));
        }
        if !self.price.is_finite() || self.price <= 0.0 {
            return Err(TcaError::InvalidInput(
                "bar price must be finite and > 0".into(),
            ));
        }
        if !self.volume.is_finite() || self.volume < 0.0 {
            return Err(TcaError::InvalidInput(
                "bar volume must be finite and >= 0".into(),
            ));
        }
        if !self.mid.is_finite() || self.mid <= 0.0 {
            return Err(TcaError::InvalidInput(
                "bar mid must be finite and > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Unified error type for `tca-core`.
#[derive(serde::Deserialize, serde::Serialize, Debug, Clone, PartialEq)]
pub enum TcaError {
    InvalidInput(String),
    NumericalError(String),
    ConvergenceFailure(String),
}

impl fmt::Display for TcaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TcaError::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            TcaError::NumericalError(msg) => write!(f, "numerical error: {msg}"),
            TcaError::ConvergenceFailure(msg) => write!(f, "convergence failure: {msg}"),
        }
    }
}

impl std::error::Error for TcaError {}
