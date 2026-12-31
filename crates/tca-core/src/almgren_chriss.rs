//! Almgren-Chriss (2000/2001) Optimal Liquidation Trajectories and Mean-Variance Execution Frontier.
//!
//! References:
//! - Almgren, R. & Chriss, N. (2001). "Optimal Execution of Portfolio Transactions."
//!   *Journal of Risk*, 3(2), 5-39.
//! - Almgren, R. (2012). "Optimal Trading with Stochastic Liquidity and Volatility."
//!   *SIAM Journal on Financial Mathematics*, 3(1), 163-181.
//!
//! Implements:
//! 1. Exact discrete-time closed-form Almgren-Chriss trajectory (`x_0..x_N`, `n_1..n_N`) with
//!    overflow-free exponential-ratio evaluation (stable for all `kappa * T` from `0` to `1e9`).
//! 2. Exact closed-form expected shortfall `E(x)` and variance `V(x)`, cross-verified against
//!    direct trajectory summation.
//! 3. Continuous-time Almgren-Chriss analytical limit (`E`, `V`, `x(t)`, `v(t)`).
//! 4. Mean-variance efficient execution frontier sweeps across risk aversion `lambda`, plus
//!    root-finding solvers for target variance `V*` or target standard deviation `sigma*`.
//! 5. General time-varying / volume-profile-adaptive discrete Almgren-Chriss solver via exact
//!    O(N) symmetric positive-definite tridiagonal Thomas algorithm for intraday U-shaped liquidity
//!    and volatility curves.

use crate::types::TcaError;

/// Parameters for the discrete-time Almgren-Chriss optimal execution model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlmgrenChrissParams {
    /// Total shares to liquidate (or acquire), `X > 0`.
    pub shares: f64,
    /// Total execution horizon `T > 0` (e.g. in trading days).
    pub horizon: f64,
    /// Number of uniform discrete trading intervals `N >= 1`, with `tau = T / N`.
    pub steps: usize,
    /// Volatility in currency / sqrt(time unit) (i.e. `P_0 * daily_return_vol`). Must be `> 0`.
    pub sigma: f64,
    /// Permanent market impact slope `gamma >= 0` (`g(v) = gamma * v`, currency / share^2).
    pub gamma: f64,
    /// Temporary market impact slope `eta > 0` (`h(v) = epsilon * sgn(v) + eta * v`, currency * time / share^2).
    pub eta: f64,
    /// Fixed temporary impact cost per share `epsilon >= 0` (e.g. half-spread + per-share fee).
    pub epsilon: f64,
}

impl AlmgrenChrissParams {
    /// Interval length `tau = T / N`.
    #[inline]
    pub fn tau(&self) -> f64 {
        self.horizon / (self.steps as f64)
    }

    /// Effective temporary impact `eta_tilde = eta - 0.5 * gamma * tau`.
    #[inline]
    pub fn eta_tilde(&self) -> f64 {
        self.eta - 0.5 * self.gamma * self.tau()
    }

    pub fn validate(&self) -> Result<(), TcaError> {
        if !self.shares.is_finite() || self.shares <= 0.0 {
            return Err(TcaError::InvalidInput(
                "shares must be finite and > 0".into(),
            ));
        }
        if !self.horizon.is_finite() || self.horizon <= 0.0 {
            return Err(TcaError::InvalidInput(
                "horizon must be finite and > 0".into(),
            ));
        }
        if self.steps == 0 || self.steps >= (isize::MAX as usize) / 8 || self.tau() == 0.0 {
            return Err(TcaError::InvalidInput("steps must be >= 1".into()));
        }
        if !self.sigma.is_finite() || self.sigma <= 0.0 {
            return Err(TcaError::InvalidInput(
                "sigma must be finite and > 0".into(),
            ));
        }
        if !self.gamma.is_finite() || self.gamma < 0.0 {
            return Err(TcaError::InvalidInput(
                "gamma must be finite and >= 0".into(),
            ));
        }
        if !self.eta.is_finite() || self.eta <= 0.0 {
            return Err(TcaError::InvalidInput("eta must be finite and > 0".into()));
        }
        if !self.epsilon.is_finite() || self.epsilon < 0.0 {
            return Err(TcaError::InvalidInput(
                "epsilon must be finite and >= 0".into(),
            ));
        }
        let et = self.eta_tilde();
        if !et.is_finite() || et <= 0.0 {
            return Err(TcaError::InvalidInput(format!(
                "eta_tilde = eta - 0.5 * gamma * tau must be > 0 (got {et:.6e}); reduce tau or gamma"
            )));
        }
        Ok(())
    }
}

/// Optimal discrete-time Almgren-Chriss liquidation trajectory and risk-cost summary.
#[derive(Debug, Clone, PartialEq)]
pub struct AlmgrenChrissTrajectory {
    pub lambda: f64,
    /// Continuous urgency parameter `kappa_tilde = sqrt(lambda * sigma^2 / eta_tilde)`.
    pub kappa_tilde: f64,
    /// Discrete decay rate `kappa = acosh(1 + 0.5 * kappa_tilde^2 * tau^2) / tau`.
    pub kappa: f64,
    /// Trading half-life `ln(2) / kappa` (`f64::INFINITY` for TWAP `lambda == 0`).
    pub half_life: f64,
    /// Time grid `t_j = j * tau` for `j = 0..=N` (length `N + 1`).
    pub times: Vec<f64>,
    /// Remaining shares `x_j` at time `t_j` for `j = 0..=N` (`x_0 = X`, `x_N = 0`).
    pub holdings: Vec<f64>,
    /// Optimal trade list `n_k = x_{k-1} - x_k` for `k = 1..=N` (length `N`).
    pub trades: Vec<f64>,
    /// Expected implementation shortfall `E(x)` (currency).
    pub expected_cost: f64,
    /// Variance of implementation shortfall `V(x)` (currency^2).
    pub variance: f64,
    /// Standard deviation `sqrt(V(x))` (currency).
    pub std_dev: f64,
    /// Mean-variance objective `U(x) = E(x) + lambda * V(x)`.
    pub utility: f64,
    /// Permanent impact cost component `0.5 * gamma * X^2`.
    pub permanent_cost: f64,
    /// Fixed temporary spread/fee cost `epsilon * X`.
    pub fixed_cost: f64,
    /// Rate-dependent temporary impact cost `(eta_tilde / tau) * sum(n_k^2)`.
    pub temporary_cost: f64,
    /// Maximum single-step trade fraction `max_k (n_k / X)`.
    pub peak_trade_fraction: f64,
}

/// Summary point on the Almgren-Chriss mean-variance efficient frontier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrontierPoint {
    pub lambda: f64,
    pub kappa: f64,
    pub half_life: f64,
    pub expected_cost: f64,
    pub variance: f64,
    pub std_dev: f64,
    pub utility: f64,
    pub peak_trade_fraction: f64,
}

/// Continuous-time Almgren-Chriss analytical solution summary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuousAlmgrenChriss {
    pub lambda: f64,
    pub kappa: f64,
    pub half_life: f64,
    pub expected_cost: f64,
    pub variance: f64,
    pub std_dev: f64,
    pub utility: f64,
}

/// Numerically stable `acosh(1 + u)` for all `u >= 0`, avoiding cancellation near `u = 0`
/// and overflow for very large `u`.
#[inline]
pub fn acosh_1_plus(u: f64) -> f64 {
    if u <= 0.0 {
        return 0.0;
    }
    if u > 1e100 {
        u.ln() + std::f64::consts::LN_2
    } else {
        // acosh(1 + u) = ln(1 + u + sqrt(2u + u^2))
        (u + (u * (2.0 + u)).sqrt()).ln_1p()
    }
}

/// Overflow-safe evaluation of `sinh(a) / sinh(b)` for `0 <= a <= b`, `b > 0`.
#[inline]
fn sinh_ratio(a: f64, b: f64) -> f64 {
    if a <= 0.0 {
        return 0.0;
    }
    if b < 1e-6 {
        // Taylor: sinh(x) = x * (1 + x^2/6 + x^4/120)
        let num = a * (1.0 + a * a / 6.0);
        let den = b * (1.0 + b * b / 6.0);
        return num / den;
    }
    let exp_diff = (a - b).exp();
    let num = -(-2.0 * a).exp_m1();
    let den = -(-2.0 * b).exp_m1();
    exp_diff * (num / den)
}

/// Overflow-safe evaluation of `2 * sinh(h) * cosh(c) / sinh(b)` where `h + c <= b`, `h > 0, c >= 0, b > 0`.
#[inline]
fn trade_weight_ratio(h: f64, c: f64, b: f64) -> f64 {
    if b < 1e-6 {
        let num = 2.0 * h * (1.0 + h * h / 6.0) * (1.0 + 0.5 * c * c);
        let den = b * (1.0 + b * b / 6.0);
        return num / den;
    }
    let exp_shift = (h + c - b).exp();
    let num = (-(-2.0 * h).exp_m1()) * (1.0 + (-2.0 * c).exp());
    let den = -(-2.0 * b).exp_m1();
    exp_shift * (num / den)
}

/// Computes the exact discrete-time Almgren-Chriss (2001) optimal liquidation trajectory.
pub fn solve_almgren_chriss(
    params: &AlmgrenChrissParams,
    lambda: f64,
) -> Result<AlmgrenChrissTrajectory, TcaError> {
    params.validate()?;
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(TcaError::InvalidInput(
            "lambda must be finite and >= 0".into(),
        ));
    }

    let n = params.steps;
    let x0 = params.shares;
    let t_total = params.horizon;
    let tau = params.tau();
    let eta_tilde = params.eta_tilde();

    let mut times = Vec::with_capacity(n + 1);
    let mut holdings = Vec::with_capacity(n + 1);
    let mut trades = Vec::with_capacity(n);

    for j in 0..=n {
        times.push((j as f64) * tau);
    }

    let kappa_tilde = lambda.sqrt() * params.sigma / eta_tilde.sqrt();
    let kappa_tau = 2.0 * (0.5 * kappa_tilde * tau).asinh();
    if !kappa_tau.is_finite() {
        return Err(TcaError::NumericalError("AC rate overflow".into()));
    }
    let kappa = kappa_tau / tau;
    let kappa_t = kappa * t_total;

    if lambda == 0.0 || kappa_t < 1e-12 {
        // Exact TWAP limit
        let trade_each = x0 / (n as f64);
        for j in 0..=n {
            let rem = if j == n {
                0.0
            } else {
                x0 * ((n - j) as f64) / (n as f64)
            };
            holdings.push(rem);
        }
        trades.resize(n, trade_each);
    } else {
        holdings.push(x0);
        for j in 1..n {
            let rem_time = t_total - (j as f64) * tau;
            holdings.push(x0 * sinh_ratio(kappa * rem_time, kappa_t));
        }
        holdings.push(0.0);

        let h = 0.5 * kappa_tau;
        for k in 1..=n {
            let c = kappa * (t_total - ((k as f64) - 0.5) * tau);
            trades.push(x0 * trade_weight_ratio(h, c, kappa_t));
        }
    }

    let permanent_cost = 0.5 * params.gamma * x0 * x0;
    let fixed_cost = params.epsilon * x0;
    let sum_n2: f64 = trades.iter().map(|&nk| nk * nk).sum();
    let temporary_cost = (eta_tilde / tau) * sum_n2;
    let expected_cost = permanent_cost + fixed_cost + temporary_cost;

    let sum_x2: f64 = holdings[1..n].iter().map(|&xj| xj * xj).sum();
    let variance = params.sigma * params.sigma * tau * sum_x2;
    let std_dev = variance.sqrt();
    let utility = expected_cost + lambda * variance;
    let peak_trade_fraction = trades.iter().copied().fold(0.0_f64, f64::max) / x0;
    let half_life = if kappa > 0.0 {
        std::f64::consts::LN_2 / kappa
    } else {
        f64::INFINITY
    };

    if !utility.is_finite() || !variance.is_finite() {
        return Err(TcaError::NumericalError("AC trajectory overflow".into()));
    }
    Ok(AlmgrenChrissTrajectory {
        lambda,
        kappa_tilde,
        kappa,
        half_life,
        times,
        holdings,
        trades,
        expected_cost,
        variance,
        std_dev,
        utility,
        permanent_cost,
        fixed_cost,
        temporary_cost,
        peak_trade_fraction,
    })
}

/// Evaluates the exact discrete-time closed-form `(E(x), V(x))` directly from Almgren-Chriss (2001)
/// Eq. 18–19 without allocating trajectory vectors. Useful for ultra-fast frontier sweeps and
/// cross-verification against trajectory summation.
pub fn closed_form_ev(params: &AlmgrenChrissParams, lambda: f64) -> Result<(f64, f64), TcaError> {
    let point = frontier_point(params, lambda)?;
    Ok((point.expected_cost, point.variance))
}

fn frontier_point(p: &AlmgrenChrissParams, lambda: f64) -> Result<FrontierPoint, TcaError> {
    p.validate()?;
    if !lambda.is_finite() || lambda < 0.0 {
        return Err(TcaError::InvalidInput(
            "lambda must be finite and >= 0".into(),
        ));
    }
    let n = p.steps as f64;
    let tau = p.tau();
    let eta = p.eta_tilde();
    let a = 2.0 * (0.5 * lambda.sqrt() * p.sigma / eta.sqrt() * tau).asinh();
    let z = a * n;
    let kappa = a / tau;
    let d = -(-2.0 * z).exp_m1();
    let scale = if z == 0.0 {
        0.5 / n
    } else {
        -(-a).exp_m1() / d
    };
    let cross = (-(2.0 * n - 1.0) * a).exp();
    let peak = scale * (1.0 + cross);
    // Sum squared trades and post-trade holdings as fractions of initial inventory.
    // Expand the latter near zero where the two geometric sums almost cancel.
    let (sn, sx) = if p.steps == 1 {
        (1.0, 0.0)
    } else if z < 0.01 {
        let m = (n - 1.0) * n;
        let a2 = (n - 1.0) * (2.0 * n - 1.0) / (6.0 * n);
        let a4 = a2 * (3.0 * m - 1.0) / (5.0 * n * n);
        let a6 = a2 * (3.0 * m * m - 3.0 * m + 1.0) / (7.0 * n.powi(4));
        let w = a2 + z * z * ((a4 - a2) / 3.0 + z * z * (2.0 * a6 - 5.0 * a4 + 3.0 * a2) / 45.0);
        (peak - 4.0 * (0.5 * a).sinh().powi(2) * w, w)
    } else {
        let g = -(-2.0 * a).exp_m1();
        let tail = (-2.0 * z).exp();
        let sn = scale * scale * (-(-4.0 * z).exp_m1() / g + 2.0 * n * cross);
        let sx = ((-2.0 * a).exp() * -(-2.0 * (n - 1.0) * a).exp_m1() / g * (1.0 + tail)
            - 2.0 * (n - 1.0) * tail)
            / (d * d);
        (sn, sx)
    };
    let expected_cost =
        (0.5 * p.gamma + eta / tau * sn) * p.shares * p.shares + p.epsilon * p.shares;
    let variance = (p.sigma * p.shares).powi(2) * tau * sx;
    let utility = expected_cost + lambda * variance;
    if !utility.is_finite() || !kappa.is_finite() || variance < 0.0 {
        return Err(TcaError::NumericalError("invalid frontier moments".into()));
    }
    Ok(FrontierPoint {
        lambda,
        kappa,
        half_life: std::f64::consts::LN_2 / kappa,
        expected_cost,
        variance,
        std_dev: variance.sqrt(),
        utility,
        peak_trade_fraction: peak,
    })
}

/// Computes the continuous-time Almgren-Chriss analytical limit (`N -> infinity`).
pub fn solve_continuous_almgren_chriss(
    shares: f64,
    horizon: f64,
    sigma: f64,
    gamma: f64,
    eta: f64,
    epsilon: f64,
    lambda: f64,
) -> Result<ContinuousAlmgrenChriss, TcaError> {
    if ![shares, horizon, sigma, gamma, eta, epsilon, lambda]
        .iter()
        .all(|x| x.is_finite())
        || shares <= 0.0
        || horizon <= 0.0
        || sigma <= 0.0
        || eta <= 0.0
        || gamma < 0.0
        || epsilon < 0.0
        || lambda < 0.0
    {
        return Err(TcaError::InvalidInput(
            "invalid continuous Almgren-Chriss parameters".into(),
        ));
    }
    let kappa = lambda.sqrt() * sigma / eta.sqrt();
    let kt = kappa * horizon;
    let base = 0.5 * gamma * shares * shares + epsilon * shares;

    let (e_temp, variance) = if kt < 0.005 {
        // Continuous TWAP limit:
        // E_temp = (eta * X^2 / T) * (1 + (kT)^4 / 45)
        // V      = (sigma^2 * X^2 * T / 3) * (1 - 2 * (kT)^2 / 15)
        let kt2 = kt * kt;
        let e_t = (eta * shares * shares / horizon) * (1.0 + (kt2 * kt2) / 45.0);
        let v = (sigma * sigma * shares * shares * horizon / 3.0)
            * (1.0 - 2.0 * kt2 / 15.0 + 2.0 * kt2 * kt2 / 105.0);
        (e_t, v)
    } else if kt > 300.0 {
        let e_t = 0.5 * eta * kappa * shares * shares;
        let v = (sigma * sigma * shares * shares) / (2.0 * kappa);
        (e_t, v)
    } else {
        // Exact continuous-time integrals of v(t)^2 and x(t)^2:
        // E_temp = 0.5 * eta * kappa * X^2 * (sinh(2*kT) + 2*kT) / (2 * sinh^2(kT))
        // V      = (sigma^2 * X^2 / (2*kappa)) * (sinh(2*kT) - 2*kT) / (2 * sinh^2(kT))
        let sinh_kt = kt.sinh();
        let denom = 2.0 * sinh_kt * sinh_kt;
        let sinh_2kt = (2.0 * kt).sinh();
        let e_t = 0.5 * eta * kappa * shares * shares * (sinh_2kt + 2.0 * kt) / denom;
        let v = (sigma * sigma * shares * shares / (2.0 * kappa)) * (sinh_2kt - 2.0 * kt) / denom;
        (e_t, v.max(0.0))
    };

    let expected_cost = base + e_temp;
    let half_life = if kappa > 0.0 {
        std::f64::consts::LN_2 / kappa
    } else {
        f64::INFINITY
    };

    if !(expected_cost + lambda * variance).is_finite() {
        return Err(TcaError::NumericalError("continuous AC overflow".into()));
    }
    Ok(ContinuousAlmgrenChriss {
        lambda,
        kappa,
        half_life,
        expected_cost,
        variance,
        std_dev: variance.sqrt(),
        utility: expected_cost + lambda * variance,
    })
}

/// Sweeps the Almgren-Chriss mean-variance efficient frontier over explicit `lambdas`.
pub fn efficient_frontier(
    params: &AlmgrenChrissParams,
    lambdas: &[f64],
) -> Result<Vec<FrontierPoint>, TcaError> {
    params.validate()?;
    if lambdas.is_empty() {
        return Err(TcaError::InvalidInput(
            "lambdas slice must not be empty".into(),
        ));
    }
    lambdas
        .iter()
        .map(|&lam| frontier_point(params, lam))
        .collect()
}

/// Generates a log-spaced frontier sweep from `lambda = 0` (TWAP) through `[lambda_min, lambda_max]`.
pub fn efficient_frontier_logspace(
    params: &AlmgrenChrissParams,
    lambda_min: f64,
    lambda_max: f64,
    points: usize,
) -> Result<Vec<FrontierPoint>, TcaError> {
    if points < 2 {
        return Err(TcaError::InvalidInput("points must be >= 2".into()));
    }
    if !lambda_min.is_finite()
        || !lambda_max.is_finite()
        || lambda_min <= 0.0
        || lambda_max <= lambda_min
    {
        return Err(TcaError::InvalidInput(
            "require 0 < lambda_min < lambda_max".into(),
        ));
    }
    let mut lambdas = Vec::with_capacity(points);
    lambdas.push(0.0);
    let log_min = lambda_min.ln();
    let log_max = lambda_max.ln();
    let denom = (points - 2).max(1) as f64;
    for i in 0..(points - 1) {
        let frac = (i as f64) / denom;
        lambdas.push((log_min + frac * (log_max - log_min)).exp());
    }
    lambdas[points - 1] = lambda_max;
    efficient_frontier(params, &lambdas)
}

/// Solves for the exact risk aversion `lambda*` achieving a target variance `target_variance`
/// along the monotonically decreasing Almgren-Chriss variance frontier `V(lambda)`.
pub fn solve_lambda_for_target_variance(
    params: &AlmgrenChrissParams,
    target_variance: f64,
) -> Result<AlmgrenChrissTrajectory, TcaError> {
    params.validate()?;
    if !target_variance.is_finite() || target_variance < 0.0 {
        return Err(TcaError::InvalidInput(
            "target_variance must be finite and >= 0".into(),
        ));
    }
    let twap = solve_almgren_chriss(params, 0.0)?;
    if target_variance >= twap.variance {
        return Ok(twap);
    }
    if target_variance == 0.0 {
        return Err(TcaError::InvalidInput(
            "zero variance requires infinite risk aversion".into(),
        ));
    }

    // Bracket lambda such that V(lo) >= target >= V(hi)
    let mut lo = 0.0_f64;
    let mut hi = (params.eta_tilde()
        / (params.sigma * params.sigma * params.horizon * params.horizon))
        .max(1e-12);
    for _ in 0..512 {
        let (_, v_hi) = closed_form_ev(params, hi)?;
        if v_hi <= target_variance {
            break;
        }
        lo = hi;
        hi *= 4.0;
        if !hi.is_finite() {
            return Err(TcaError::ConvergenceFailure(
                "failed to bracket target_variance".into(),
            ));
        }
    }

    if closed_form_ev(params, hi)?.1 > target_variance {
        return Err(TcaError::ConvergenceFailure(
            "unbracketed target variance".into(),
        ));
    }
    // Safeguarded bisection (monotone decreasing V(lambda)) to machine tolerance
    for _ in 0..100 {
        let mid = if lo == 0.0 {
            0.5 * hi
        } else {
            lo.sqrt() * hi.sqrt()
        };
        let (_, v_mid) = closed_form_ev(params, mid)?;
        if (v_mid - target_variance).abs() <= target_variance * 1e-11 {
            return solve_almgren_chriss(params, mid);
        }
        if v_mid > target_variance {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo) <= hi * 1e-13 {
            break;
        }
    }
    solve_almgren_chriss(params, lo + 0.5 * (hi - lo))
}

/// Time-varying (inhomogeneous) discrete Almgren-Chriss profile for U-shaped intraday volume
/// and volatility curves.
#[derive(Debug, Clone, PartialEq)]
pub struct TimeVaryingProfile {
    pub shares: f64,
    /// Interval durations `tau_k > 0`, length `N`.
    pub taus: Vec<f64>,
    /// Per-interval volatility `sigma_k > 0` (currency / sqrt(time)), length `N`.
    pub sigmas: Vec<f64>,
    /// Per-interval temporary impact slope `eta_k > 0`, length `N`.
    pub etas: Vec<f64>,
    /// Constant permanent impact slope `gamma >= 0`.
    pub gamma: f64,
    /// Fixed spread/fee cost per share `epsilon >= 0`.
    pub epsilon: f64,
}

/// Solves the general time-varying Almgren-Chriss optimal execution problem using an exact O(N)
/// symmetric positive-definite tridiagonal Thomas solver.
///
/// Minimizes:
///   `E(x) + lambda * V(x)`
/// where:
///   `E(x) = 0.5 * gamma * X^2 + epsilon * X + sum_{k=1}^N (eta_k / tau_k - 0.5 * gamma) * (x_{k-1} - x_k)^2`
///   `V(x) = sum_{j=1}^{N-1} sigma_j^2 * tau_j * x_j^2`
///
/// When `taus`, `sigmas`, and `etas` are uniform, the solution matches `solve_almgren_chriss`
/// to full double-precision accuracy.
pub fn solve_time_varying_almgren_chriss(
    profile: &TimeVaryingProfile,
    lambda: f64,
) -> Result<AlmgrenChrissTrajectory, TcaError> {
    let n = profile.taus.len();
    if n == 0 || profile.sigmas.len() != n || profile.etas.len() != n {
        return Err(TcaError::InvalidInput(
            "taus, sigmas, and etas must have equal non-zero length".into(),
        ));
    }
    if !profile.shares.is_finite() || profile.shares <= 0.0 || !lambda.is_finite() || lambda < 0.0 {
        return Err(TcaError::InvalidInput(
            "shares must be > 0 and lambda must be >= 0".into(),
        ));
    }
    if !profile.gamma.is_finite()
        || profile.gamma < 0.0
        || !profile.epsilon.is_finite()
        || profile.epsilon < 0.0
    {
        return Err(TcaError::InvalidInput(
            "gamma and epsilon must be finite and >= 0".into(),
        ));
    }

    let mut alphas = Vec::with_capacity(n);
    let mut times = Vec::with_capacity(n + 1);
    let mut t_acc = 0.0;
    times.push(0.0);

    for k in 0..n {
        let tau = profile.taus[k];
        let sig = profile.sigmas[k];
        let eta = profile.etas[k];
        if !tau.is_finite()
            || tau <= 0.0
            || !sig.is_finite()
            || sig <= 0.0
            || !eta.is_finite()
            || eta <= 0.0
        {
            return Err(TcaError::InvalidInput(
                "all taus, sigmas, and etas must be finite and > 0".into(),
            ));
        }
        let alpha = eta / tau - 0.5 * profile.gamma;
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(TcaError::InvalidInput(format!(
                "interval {k}: eta_k / tau_k - 0.5 * gamma must be > 0"
            )));
        }
        alphas.push(alpha);
        t_acc += tau;
        times.push(t_acc);
    }

    let x0 = profile.shares;
    let mut holdings = vec![0.0_f64; n + 1];
    holdings[0] = x0;
    holdings[n] = 0.0;

    if n > 1 {
        let m = n - 1; // unknowns x_1 .. x_{N-1}
        let mut diag = Vec::with_capacity(m);
        let mut upper = Vec::with_capacity(m);
        let mut lower = Vec::with_capacity(m);
        let mut rhs = vec![0.0_f64; m];

        for j in 0..m {
            // j corresponds to holding x_{j+1} (1-based index j+1)
            // Variance term on x_{j+1} uses sigma_{j+1}^2 * tau_{j+1} (interval k = j+1 -> 0-based index j)
            // matching Almgren-Chriss V(x) = sum_{j=1}^{N-1} sigma_j^2 * tau_j * x_j^2
            let a_left = alphas[j];
            let a_right = alphas[j + 1];
            let beta = profile.sigmas[j] * profile.sigmas[j] * profile.taus[j];
            diag.push(a_left + a_right + lambda * beta);
            lower.push(if j == 0 { 0.0 } else { -a_left });
            upper.push(if j + 1 == m { 0.0 } else { -a_right });
        }
        rhs[0] = alphas[0] * x0;

        // Forward sweep (Thomas algorithm for SPD tridiagonal system)
        for i in 1..m {
            let w = lower[i] / diag[i - 1];
            diag[i] -= w * upper[i - 1];
            rhs[i] -= w * rhs[i - 1];
        }

        // Back substitution
        holdings[m] = rhs[m - 1] / diag[m - 1];
        for i in (0..(m - 1)).rev() {
            holdings[i + 1] = (rhs[i] - upper[i] * holdings[i + 2]) / diag[i];
        }
    }

    let mut trades = Vec::with_capacity(n);
    let mut temp_cost = 0.0;
    let mut peak_trade = 0.0_f64;
    for k in 0..n {
        let nk = holdings[k] - holdings[k + 1];
        trades.push(nk);
        temp_cost += alphas[k] * nk * nk;
        peak_trade = peak_trade.max(nk);
    }

    let mut variance = 0.0;
    for ((&x, &sig), &tau) in holdings[1..n]
        .iter()
        .zip(&profile.sigmas)
        .zip(&profile.taus)
    {
        variance += sig * sig * tau * x * x;
    }

    let permanent_cost = 0.5 * profile.gamma * x0 * x0;
    let fixed_cost = profile.epsilon * x0;
    let expected_cost = permanent_cost + fixed_cost + temp_cost;
    let std_dev = variance.sqrt();
    let utility = expected_cost + lambda * variance;

    // Effective average kappa for diagnostics
    let avg_sigma2: f64 = profile.sigmas.iter().map(|s| s * s).sum::<f64>() / (n as f64);
    let avg_eta: f64 = profile.etas.iter().sum::<f64>() / (n as f64);
    let kappa_tilde = (lambda * avg_sigma2 / avg_eta).sqrt();

    if !utility.is_finite() || !variance.is_finite() {
        return Err(TcaError::NumericalError("AC trajectory overflow".into()));
    }
    Ok(AlmgrenChrissTrajectory {
        lambda,
        kappa_tilde,
        kappa: kappa_tilde,
        half_life: if kappa_tilde > 0.0 {
            std::f64::consts::LN_2 / kappa_tilde
        } else {
            f64::INFINITY
        },
        times,
        holdings,
        trades,
        expected_cost,
        variance,
        std_dev,
        utility,
        permanent_cost,
        fixed_cost,
        temporary_cost: temp_cost,
        peak_trade_fraction: peak_trade / x0,
    })
}
