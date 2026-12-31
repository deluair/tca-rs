//! Nonlinear square-root market impact calibration, Gatheral (2010) transient decay propagator,
//! Kissell-Glantz I-Star ($I^*$) model, and temporary vs. permanent impact separation.
//!
//! References:
//! - Almgren, R., Thum, C., Hauptmann, E., & Li, H. (2005). "Direct Estimation of Equity Market Impact."
//!   *Risk*, 18(7), 58-62.
//! - Gatheral, J. (2010). "No-Dynamic-Arbitrage and Market Impact."
//!   *Quantitative Finance*, 10(7), 749-759.
//! - Kissell, R. & Glantz, M. (2003). *Optimal Trading Strategies*. AMACOM.
//! - Kissell, R. (2013). *The Science of Algorithmic Trading and Portfolio Management*.

use crate::types::TcaError;

/// Canonical square-root market impact law (Barra / Bouchaud / Almgren et al. 2005):
///   `I_bps = y_coeff * daily_vol * (order_qty / adv)^delta * 10_000`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SquareRootLawParams {
    /// Dimensionless scaling constant `Y` (typically 0.5 - 1.0 for institutional equities).
    pub y_coeff: f64,
    /// Size concavity exponent `delta` (canonical square-root law: `0.5`).
    pub delta: f64,
    /// Permanent fraction of total impact in `[0.0, 1.0]` (typically 0.25 - 0.50).
    pub permanent_fraction: f64,
}

impl Default for SquareRootLawParams {
    fn default() -> Self {
        Self {
            y_coeff: 0.70,
            delta: 0.5,
            permanent_fraction: 0.35,
        }
    }
}

/// Impact estimate decomposed into temporary and permanent components (in basis points).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactBreakdown {
    pub total_bps: f64,
    pub temporary_bps: f64,
    pub permanent_bps: f64,
    pub i_star_bps: f64,
    pub participation_rate: f64,
}

/// Evaluates the square-root market impact law.
pub fn square_root_impact(
    params: &SquareRootLawParams,
    order_qty: f64,
    adv: f64,
    daily_vol: f64,
) -> Result<ImpactBreakdown, TcaError> {
    if ![order_qty, adv, daily_vol, params.y_coeff, params.delta]
        .iter()
        .all(|v| v.is_finite())
        || order_qty <= 0.0
        || adv <= 0.0
        || daily_vol < 0.0
        || params.y_coeff < 0.0
        || params.delta <= 0.0
    {
        return Err(TcaError::InvalidInput(
            "order_qty, adv, delta must be > 0 and daily_vol, y_coeff >= 0".into(),
        ));
    }
    if !(0.0..=1.0).contains(&params.permanent_fraction) {
        return Err(TcaError::InvalidInput(
            "permanent_fraction must be in [0, 1]".into(),
        ));
    }
    let size_ratio = order_qty / adv;
    let total_bps = params.y_coeff * daily_vol * size_ratio.powf(params.delta) * 10_000.0;
    if !total_bps.is_finite() || !size_ratio.is_finite() {
        return Err(TcaError::NumericalError(
            "square root impact overflow".into(),
        ));
    }
    let permanent_bps = total_bps * params.permanent_fraction;
    let temporary_bps = total_bps - permanent_bps;
    Ok(ImpactBreakdown {
        total_bps,
        temporary_bps,
        permanent_bps,
        i_star_bps: total_bps,
        participation_rate: size_ratio,
    })
}

/// Kissell-Glantz I-Star (`I*`) institutional impact model parameters.
///
/// Formulas:
/// - Instantaneous impact (bps):
///   `I* = a1 * (Q / ADV)^a2 * sigma^a3`
///   where `sigma` is annualized or daily volatility (matching the calibration convention;
///   throughout `tca-core` we use daily return volatility in decimal, e.g. `0.02`, unless
///   calibrated otherwise).
/// - Market Impact decomposition given Percentage of Volume `POV in (0, 1]`:
///   `MI_perm = (1 - b1) * I*`
///   `MI_temp = b1 * I* * POV^a4`
///   `MI_total = MI_temp + MI_perm = I* * (b1 * POV^a4 + (1 - b1))`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KissellIStarParams {
    /// Scale coefficient `a1 > 0` (in bps units matching volatility convention).
    pub a1: f64,
    /// Order-size exponent `a2 > 0` (typically 0.4 - 0.8).
    pub a2: f64,
    /// Volatility exponent `a3 > 0` (typically ~1.0).
    pub a3: f64,
    /// Temporary impact fraction `b1 in [0, 1]` (typically 0.80 - 0.95).
    pub b1: f64,
    /// POV concavity exponent `a4 > 0` (typically 0.4 - 0.7).
    pub a4: f64,
}

impl Default for KissellIStarParams {
    fn default() -> Self {
        // Institutional equity defaults calibrated for daily decimal volatility (e.g. 0.02)
        Self {
            a1: 7500.0,
            a2: 0.50,
            a3: 1.00,
            b1: 0.88,
            a4: 0.50,
        }
    }
}

impl KissellIStarParams {
    pub fn validate(&self) -> Result<(), TcaError> {
        if !self.a1.is_finite() || self.a1 <= 0.0 {
            return Err(TcaError::InvalidInput("a1 must be finite and > 0".into()));
        }
        if !self.a2.is_finite() || self.a2 <= 0.0 {
            return Err(TcaError::InvalidInput("a2 must be finite and > 0".into()));
        }
        if !self.a3.is_finite() || self.a3 <= 0.0 {
            return Err(TcaError::InvalidInput("a3 must be finite and > 0".into()));
        }
        if !self.b1.is_finite() || !(0.0..=1.0).contains(&self.b1) {
            return Err(TcaError::InvalidInput(
                "b1 must be finite and in [0, 1]".into(),
            ));
        }
        if !self.a4.is_finite() || self.a4 <= 0.0 {
            return Err(TcaError::InvalidInput("a4 must be finite and > 0".into()));
        }
        Ok(())
    }
}

/// Evaluates Kissell-Glantz I-Star (`I*`) market impact and temporary/permanent breakdown.
pub fn kissell_istar_impact(
    params: &KissellIStarParams,
    size_adv: f64,
    volatility: f64,
    pov: f64,
) -> Result<ImpactBreakdown, TcaError> {
    params.validate()?;
    if !size_adv.is_finite() || size_adv <= 0.0 {
        return Err(TcaError::InvalidInput(
            "size_adv must be finite and > 0".into(),
        ));
    }
    if !volatility.is_finite() || volatility <= 0.0 {
        return Err(TcaError::InvalidInput(
            "volatility must be finite and > 0".into(),
        ));
    }
    if !pov.is_finite() || pov <= 0.0 || pov > 1.0 {
        return Err(TcaError::InvalidInput(
            "pov must be finite and in (0, 1]".into(),
        ));
    }
    let i_star = params.a1 * size_adv.powf(params.a2) * volatility.powf(params.a3);
    if !i_star.is_finite() {
        return Err(TcaError::NumericalError("I-star overflow".into()));
    }
    let permanent_bps = (1.0 - params.b1) * i_star;
    let temporary_bps = params.b1 * i_star * pov.powf(params.a4);
    Ok(ImpactBreakdown {
        total_bps: temporary_bps + permanent_bps,
        temporary_bps,
        permanent_bps,
        i_star_bps: i_star,
        participation_rate: pov,
    })
}

/// Historical trade observation for calibrating Kissell-Glantz I-Star impact parameters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactObservation {
    /// Order size as fraction of ADV (`Q / ADV > 0`).
    pub size_adv: f64,
    /// Daily return volatility (`sigma > 0`).
    pub volatility: f64,
    /// Realized participation rate (`POV in (0, 1]`).
    pub pov: f64,
    /// Observed market impact / execution shortfall in basis points.
    pub observed_impact_bps: f64,
}

/// Diagnostics from Levenberg-Marquardt nonlinear least-squares calibration.
#[derive(Debug, Clone, PartialEq)]
pub struct CalibrationResult<P> {
    pub params: P,
    pub iterations: usize,
    pub converged: bool,
    pub sse: f64,
    pub rmse_bps: f64,
    pub mae_bps: f64,
    pub r_squared: f64,
}

use nalgebra::{DMatrix, DVector};

// Factor the undamped, column-scaled Jacobian once per iteration. A positive
// damping parameter must never conceal unidentified coefficients.
fn lm_direction<const P: usize>(
    mut j: DMatrix<f64>,
    residual: &DVector<f64>,
) -> Result<(f64, impl Fn(f64) -> [f64; P]), TcaError> {
    let mut scale = [0.0; P];
    let mut grad = 0.0_f64;
    for (k, mut col) in j.column_iter_mut().enumerate() {
        scale[k] = col.norm();
        if !scale[k].is_finite() || scale[k] == 0.0 {
            return Err(TcaError::NumericalError("invalid Jacobian column".into()));
        }
        grad = grad.max(col.dot(residual).abs());
        col /= scale[k];
    }
    let tol = f64::EPSILON * j.nrows() as f64;
    let svd = j
        .try_svd(true, true, f64::EPSILON, 1000)
        .ok_or_else(|| TcaError::NumericalError("SVD failed".into()))?;
    let d = svd.singular_values;
    if d[P - 1] <= tol * d[0] {
        return Err(TcaError::NumericalError(
            "rank deficient calibration Jacobian".into(),
        ));
    }
    let ut_r = svd.u.unwrap().tr_mul(residual);
    let vt = svd.v_t.unwrap();
    Ok((grad, move |mu: f64| {
        std::array::from_fn(|k| {
            -(0..P)
                .map(|i| vt[(i, k)] * d[i] * ut_r[i] / (d[i] * d[i] + mu))
                .sum::<f64>()
                / scale[k]
        })
    }))
}

/// Calibrates Kissell-Glantz I-Star parameters `(a1, a2, a3, b1, a4)` from historical execution
/// observations via analytical-Jacobian damped Levenberg-Marquardt nonlinear least squares.
///
/// Reparameterizes unconstrained optimization coordinates `(ln a1, ln a2, ln a3, logit(b1), ln a4)`
/// so positivity (`a1, a2, a3, a4 > 0`) and unit-interval (`b1 in (0, 1)`) constraints hold strictly
/// throughout every iteration.
pub fn calibrate_kissell_istar(
    observations: &[ImpactObservation],
    initial: KissellIStarParams,
    max_iter: usize,
    tol: f64,
) -> Result<CalibrationResult<KissellIStarParams>, TcaError> {
    if observations.len() < 5 {
        return Err(TcaError::InvalidInput(
            "need at least 5 observations to calibrate 5-parameter Kissell I-Star model".into(),
        ));
    }
    initial.validate()?;
    for obs in observations {
        if !obs.size_adv.is_finite()
            || obs.size_adv <= 0.0
            || !obs.volatility.is_finite()
            || obs.volatility <= 0.0
            || !obs.pov.is_finite()
            || obs.pov <= 0.0
            || obs.pov > 1.0
            || !obs.observed_impact_bps.is_finite()
        {
            return Err(TcaError::InvalidInput("invalid impact observation".into()));
        }
    }

    // Precompute logs for speed & precision
    let n = observations.len();
    let mut ln_q = Vec::with_capacity(n);
    let mut ln_s = Vec::with_capacity(n);
    let mut ln_p = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    for obs in observations {
        ln_q.push(obs.size_adv.ln());
        ln_s.push(obs.volatility.ln());
        ln_p.push(obs.pov.ln());
        y.push(obs.observed_impact_bps);
    }

    // Unconstrained coordinates u = [ln a1, ln a2, ln a3, logit(b1), ln a4]
    let b1_clamped = initial.b1.clamp(1e-4, 1.0 - 1e-4);
    let mut u = [
        initial.a1.ln(),
        initial.a2.ln(),
        initial.a3.ln(),
        (b1_clamped / (1.0 - b1_clamped)).ln(),
        initial.a4.ln(),
    ];

    let decode = |v: &[f64; 5]| -> KissellIStarParams {
        let a1 = v[0].clamp(-20.0, 20.0).exp();
        let a2 = v[1].clamp(-6.0, 3.0).exp();
        let a3 = v[2].clamp(-6.0, 3.0).exp();
        let z = v[3].clamp(-12.0, 12.0);
        let b1 = 1.0 / (1.0 + (-z).exp());
        let a4 = v[4].clamp(-6.0, 3.0).exp();
        KissellIStarParams { a1, a2, a3, b1, a4 }
    };

    let eval_sse = |v: &[f64; 5]| -> f64 {
        let p = decode(v);
        let mut sse = 0.0;
        for i in 0..n {
            let istar = p.a1 * (p.a2 * ln_q[i] + p.a3 * ln_s[i]).exp();
            let pov_pow = (p.a4 * ln_p[i]).exp();
            let pred = istar * (p.b1 * pov_pow + (1.0 - p.b1));
            let r = pred - y[i];
            sse += r * r;
        }
        sse
    };

    if max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(TcaError::InvalidInput(
            "invalid iteration limit or tolerance".into(),
        ));
    }
    let mut damping = 1e-3_f64;
    let mut current_sse = eval_sse(&u);
    if !current_sse.is_finite() {
        return Err(TcaError::NumericalError("nonfinite initial loss".into()));
    }
    let mut converged = false;
    let mut iter_done = 0usize;

    for iter in 0..max_iter {
        iter_done = iter + 1;
        let p = decode(&u);
        let mut j = DMatrix::zeros(n, 5);
        let mut residual = DVector::zeros(n);
        for i in 0..n {
            let istar = p.a1 * (p.a2 * ln_q[i] + p.a3 * ln_s[i]).exp();
            let pov_pow = (p.a4 * ln_p[i]).exp();
            let factor = p.b1 * pov_pow + (1.0 - p.b1);
            let pred = istar * factor;
            let r = pred - y[i];

            // Analytical Jacobian wrt unconstrained u:
            // d(pred)/d(ln a1) = pred
            // d(pred)/d(ln a2) = pred * a2 * ln(Q/ADV)
            // d(pred)/d(ln a3) = pred * a3 * ln(sigma)
            // d(pred)/d(logit b1) = istar * (pov^a4 - 1) * b1 * (1 - b1)
            // d(pred)/d(ln a4) = istar * b1 * pov^a4 * a4 * ln(pov)
            let jac = [
                pred,
                pred * p.a2 * ln_q[i],
                pred * p.a3 * ln_s[i],
                istar * (pov_pow - 1.0) * p.b1 * (1.0 - p.b1),
                istar * p.b1 * pov_pow * p.a4 * ln_p[i],
            ];

            residual[i] = r;
            for k in 0..5 {
                j[(i, k)] = jac[k];
            }
        }
        let (grad_inf, direction) = lm_direction::<5>(j, &residual)?;
        if grad_inf < tol {
            converged = true;
            break;
        }

        // Damped LM step search
        let mut accepted = false;
        for _ in 0..12 {
            let step = direction(damping);
            {
                let mut u_cand = u;
                let mut step_norm2 = 0.0;
                for k in 0..5 {
                    u_cand[k] += step[k];
                    step_norm2 += step[k] * step[k];
                }
                let cand_sse = eval_sse(&u_cand);
                if cand_sse < current_sse {
                    let rel_improv = (current_sse - cand_sse) / (current_sse + 1e-15);
                    u = u_cand;
                    current_sse = cand_sse;
                    damping = (damping * 0.3).max(1e-12);
                    accepted = true;
                    if rel_improv < tol * 1e-2 || step_norm2.sqrt() < tol {
                        converged = true;
                    }
                    break;
                }
            }
            damping = (damping * 5.0).min(1e12);
        }

        if converged || !accepted {
            break;
        }
    }

    let final_params = decode(&u);
    let y_mean: f64 = y.iter().sum::<f64>() / (n as f64);
    let mut sst = 0.0;
    let mut sae = 0.0;
    for i in 0..n {
        let istar = final_params.a1 * (final_params.a2 * ln_q[i] + final_params.a3 * ln_s[i]).exp();
        let pred =
            istar * (final_params.b1 * (final_params.a4 * ln_p[i]).exp() + (1.0 - final_params.b1));
        sae += (pred - y[i]).abs();
        let dy = y[i] - y_mean;
        sst += dy * dy;
    }
    let rmse_bps = (current_sse / (n as f64)).sqrt();
    let mae_bps = sae / (n as f64);
    if sst == 0.0 {
        return Err(TcaError::InvalidInput("constant response".into()));
    }
    let r_squared = 1.0 - current_sse / sst;

    Ok(CalibrationResult {
        params: final_params,
        iterations: iter_done,
        converged,
        sse: current_sse,
        rmse_bps,
        mae_bps,
        r_squared,
    })
}

/// Decay kernel family for the Gatheral (2010) transient market impact propagator model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DecayKernel {
    /// Power-law transient decay `K(tau) = (1 + tau / tau_0)^(-gamma)` with `tau_0 > 0, gamma > 0`.
    /// The shift keeps the instantaneous value finite.
    PowerLaw { tau_0: f64, gamma: f64 },
    /// Exponential (Obizhaeva-Wang) transient decay `K(tau) = exp(-rho * tau)` with `rho > 0`.
    Exponential { rho: f64 },
}

impl DecayKernel {
    pub fn validate(&self) -> Result<(), TcaError> {
        match *self {
            DecayKernel::PowerLaw { tau_0, gamma } => {
                if !tau_0.is_finite() || tau_0 <= 0.0 || !gamma.is_finite() || gamma <= 0.0 {
                    return Err(TcaError::InvalidInput(
                        "PowerLaw kernel requires finite tau_0 > 0 and gamma > 0".into(),
                    ));
                }
            }
            DecayKernel::Exponential { rho } => {
                if !rho.is_finite() || rho <= 0.0 {
                    return Err(TcaError::InvalidInput(
                        "Exponential kernel requires finite rho > 0".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Evaluates kernel `K(tau)` for `tau >= 0`.
    #[inline]
    pub fn eval(&self, tau: f64) -> f64 {
        let t = tau.max(0.0);
        match *self {
            DecayKernel::PowerLaw { tau_0, gamma } => (1.0 + t / tau_0).powf(-gamma),
            DecayKernel::Exponential { rho } => (-rho * t).exp(),
        }
    }

    /// Exact first antiderivative `F(u) = integral_0^u K(tau) dtau`.
    #[inline]
    pub fn integral_1(&self, u: f64) -> f64 {
        if u <= 0.0 {
            return 0.0;
        }
        match *self {
            DecayKernel::PowerLaw { tau_0, gamma } => {
                let ratio = u / tau_0;
                let p = 1.0 - gamma;
                let log = ratio.ln_1p();
                if p == 0.0 {
                    tau_0 * log
                } else {
                    tau_0 * ((p * log).exp_m1() / p)
                }
            }
            DecayKernel::Exponential { rho } => -((-rho * u).exp_m1()) / rho,
        }
    }

    /// Exact second antiderivative `H(u) = integral_0^u F(w) dw`.
    #[inline]
    pub fn integral_2(&self, u: f64) -> f64 {
        if u <= 0.0 {
            return 0.0;
        }
        match *self {
            DecayKernel::PowerLaw { tau_0, gamma } => {
                let ratio = u / tau_0;
                let r = ratio;
                if r * (gamma + 3.0) < 1e-3 {
                    return u
                        * u
                        * (0.5
                            - gamma
                                * r
                                * (1.0 / 6.0
                                    - (gamma + 1.0)
                                        * r
                                        * (1.0 / 24.0 - (gamma + 2.0) * r / 120.0)));
                }
                let p = 1.0 - gamma;
                let q = 2.0 - gamma;
                let log = r.ln_1p();
                let a = |x: f64| {
                    if x == 0.0 {
                        log
                    } else {
                        (x * log).exp_m1() / x
                    }
                };
                tau_0
                    * tau_0
                    * if p.abs() < 0.5 {
                        ((1.0 + r) * a(p) - r) / q
                    } else {
                        (a(q) - r) / p
                    }
            }
            DecayKernel::Exponential { rho } => {
                let x = rho * u;
                if x < 1e-4 {
                    // Taylor: (x - 1 + e^-x) / rho^2 = u^2 * (1/2 - x/6 + x^2/24 - x^3/120)
                    u * u * (0.5 - x / 6.0 + x * x / 24.0 - x * x * x / 120.0)
                } else {
                    (u - self.integral_1(u)) / rho
                }
            }
        }
    }
}

/// Gatheral (2010) propagator model with mixed permanent + transient impact kernel:
///   `G(tau) = permanent_weight + (1 - permanent_weight) * K(tau)`
///   `f(v)   = kappa * |v|^delta * sgn(v)`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GatheralModel {
    /// Instantaneous impact scale `kappa > 0`.
    pub kappa: f64,
    /// Instantaneous rate exponent `delta in (0, 1]` (square-root: `0.5`, linear: `1.0`).
    pub delta: f64,
    /// Permanent impact fraction `c_perm in [0, 1]`.
    pub permanent_weight: f64,
    /// Transient decay kernel `K(tau)`.
    pub kernel: DecayKernel,
}

impl GatheralModel {
    pub fn validate(&self) -> Result<(), TcaError> {
        if !self.kappa.is_finite() || self.kappa <= 0.0 {
            return Err(TcaError::InvalidInput(
                "kappa must be finite and > 0".into(),
            ));
        }
        if !self.delta.is_finite() || self.delta <= 0.0 || self.delta > 1.0 {
            return Err(TcaError::InvalidInput(
                "delta must be finite and in (0, 1]".into(),
            ));
        }
        if !self.permanent_weight.is_finite() || !(0.0..=1.0).contains(&self.permanent_weight) {
            return Err(TcaError::InvalidInput(
                "permanent_weight must be finite and in [0, 1]".into(),
            ));
        }
        self.kernel.validate()
    }

    /// Instantaneous market impact function `f(v) = kappa * |v|^delta * sgn(v)`.
    #[inline]
    pub fn instantaneous_impact(&self, rate: f64) -> f64 {
        if rate == 0.0 {
            0.0
        } else {
            self.kappa * rate.abs().powf(self.delta) * rate.signum()
        }
    }

    /// Evaluates the full mixed propagator `G(tau) = c_perm + (1 - c_perm) * K(tau)`.
    #[inline]
    pub fn propagator(&self, tau: f64) -> f64 {
        self.permanent_weight + (1.0 - self.permanent_weight) * self.kernel.eval(tau)
    }

    /// Exponent screen only. The shifted kernel is bounded at zero, so passing
    /// the unshifted power-law bound does not establish absence of manipulation.
    /// - For PowerLaw kernel `(1 + tau/tau_0)^(-gamma)` with `f(v) ~ v^delta`: requires `delta + gamma >= 1`.
    /// - For Exponential kernel `exp(-rho * tau)`: exact NDA holds for linear impact `delta == 1.0`
    ///   (concave `delta < 1` with exponential decay admits round-trip price manipulation per Gatheral 2010).
    pub fn passes_exponent_screen(&self) -> bool {
        match self.kernel {
            DecayKernel::PowerLaw { gamma, .. } => self.delta + gamma >= 1.0 - 1e-12,
            DecayKernel::Exponential { .. } => (self.delta - 1.0).abs() <= 1e-9,
        }
    }

    /// Both supported kernels have a finite positive instantaneous value.
    /// For concave impact a sufficiently short, slow buy and faster sell of
    /// equal quantity has negative cost in the constant-kernel limit.
    pub fn satisfies_no_dynamic_arbitrage(&self) -> bool {
        self.validate().is_ok() && self.delta == 1.0
    }
}

/// Output of a Gatheral (2010) transient impact simulation along an execution schedule.
#[derive(Debug, Clone, PartialEq)]
pub struct GatheralSimulation {
    /// Time grid `t_0..t_N` (length `N + 1`).
    pub times: Vec<f64>,
    /// Cumulative expected price impact `Delta S(t_j)` at each grid node `t_0..t_N`.
    pub impact_path: Vec<f64>,
    /// Total expected execution cost `integral_0^T v(t) Delta S(t) dt` (exact closed-form double integral).
    pub total_execution_cost: f64,
    /// Permanent component of expected execution cost.
    pub permanent_cost: f64,
    /// Transient component of expected execution cost.
    pub transient_cost: f64,
    /// Peak price impact reached during execution.
    pub peak_impact: f64,
    /// Terminal price impact at `t_N`.
    pub terminal_impact: f64,
    /// No-dynamic-arbitrage status for the supported bounded kernels.
    pub no_dynamic_arbitrage: bool,
}

/// Simulates exact Gatheral (2010) price impact trajectory and total execution cost for a piecewise-constant
/// trade schedule `trades[k]` over intervals `taus[k]` (`k = 0..N`, trade rate `v_k = trades[k] / taus[k]`).
pub fn simulate_gatheral_schedule(
    model: &GatheralModel,
    trades: &[f64],
    taus: &[f64],
) -> Result<GatheralSimulation, TcaError> {
    model.validate()?;
    let n = trades.len();
    if n == 0 || taus.len() != n {
        return Err(TcaError::InvalidInput(
            "trades and taus must have equal non-zero length".into(),
        ));
    }

    let mut times = Vec::with_capacity(n + 1);
    let mut rates = Vec::with_capacity(n);
    let mut f_rates = Vec::with_capacity(n);
    let mut t_acc = 0.0;
    times.push(0.0);

    for k in 0..n {
        if !trades[k].is_finite() || !taus[k].is_finite() || taus[k] <= 0.0 {
            return Err(TcaError::InvalidInput(
                "trades must be finite and taus must be finite and > 0".into(),
            ));
        }
        let v = trades[k] / taus[k];
        rates.push(v);
        f_rates.push(model.instantaneous_impact(v));
        t_acc += taus[k];
        times.push(t_acc);
    }

    let c_perm = model.permanent_weight;
    let c_trans = 1.0 - c_perm;

    // Detect uniform interval spacing to precompute O(N) kernel antiderivative tables
    // instead of O(N^2) transcendental evaluations, preserving exact mathematical equivalence.
    let dt0 = taus[0];
    let is_uniform = taus.iter().all(|&dt| dt == dt0);

    let mut impact_path = vec![0.0_f64; n + 1];
    let mut peak_impact = 0.0_f64;
    let mut perm_cost = 0.0;
    let mut trans_cost = 0.0;

    if let DecayKernel::Exponential { rho } = model.kernel {
        let (mut permanent, mut transient) = (0.0, 0.0);
        for k in 0..n {
            let dt = taus[k];
            let f = f_rates[k];
            let area = model.kernel.integral_1(dt);
            perm_cost += c_perm * trades[k] * (permanent + 0.5 * f * dt);
            trans_cost += c_trans * rates[k] * (transient * area + f * model.kernel.integral_2(dt));
            permanent += f * dt;
            transient = transient * (-rho * dt).exp() + f * area;
            let impact = c_perm * permanent + c_trans * transient;
            impact_path[k + 1] = impact;
            if impact.abs() > peak_impact.abs() {
                peak_impact = impact;
            }
        }
    } else if is_uniform {
        let mut f1 = Vec::with_capacity(n + 1);
        let mut h2 = Vec::with_capacity(n + 1);
        for d in 0..=n {
            let lag = (d as f64) * dt0;
            f1.push(model.kernel.integral_1(lag));
            h2.push(model.kernel.integral_2(lag));
        }

        // Precompute kernel weights for each lag d = j - k >= 1
        // integral_{t_k}^{t_{k+1}} K(t_j - s) ds = F(d * dt) - F((d-1) * dt)
        let mut w1 = Vec::with_capacity(n + 1);
        w1.push(0.0);
        for d in 1..=n {
            w1.push(c_perm * dt0 + c_trans * (f1[d] - f1[d - 1]));
        }

        for j in 1..=n {
            let mut imp = 0.0;
            for k in 0..j {
                imp += f_rates[k] * w1[j - k];
            }
            impact_path[j] = imp;
            if imp.abs() > peak_impact.abs() {
                peak_impact = imp;
            }
        }

        // Precompute double-integral transient weights for lag d = j - k >= 1:
        // I_{j,k} = H((d+1)*dt) - 2*H(d*dt) + H((d-1)*dt)
        let self_perm = 0.5 * dt0 * dt0 * c_perm;
        let self_trans = h2[1] * c_trans;
        let cross_perm_unit = dt0 * dt0 * c_perm;
        let mut w2_trans = Vec::with_capacity(n);
        w2_trans.push(0.0);
        for d in 1..n {
            w2_trans.push((h2[d + 1] - 2.0 * h2[d] + h2[d - 1]) * c_trans);
        }

        for j in 0..n {
            let vj = rates[j];
            perm_cost += vj * f_rates[j] * self_perm;
            trans_cost += vj * f_rates[j] * self_trans;
            let mut p_acc = 0.0;
            let mut t_acc_j = 0.0;
            for k in 0..j {
                let fk = f_rates[k];
                p_acc += fk;
                t_acc_j += fk * w2_trans[j - k];
            }
            perm_cost += vj * p_acc * cross_perm_unit;
            trans_cost += vj * t_acc_j;
        }
    } else {
        // General non-uniform interval spacing
        for j in 1..=n {
            let tj = times[j];
            let mut imp = 0.0;
            for k in 0..j {
                let dt_k = taus[k];
                let trans_int = model.kernel.integral_1(tj - times[k])
                    - model.kernel.integral_1(tj - times[k + 1]);
                imp += f_rates[k] * (c_perm * dt_k + c_trans * trans_int);
            }
            impact_path[j] = imp;
            if imp.abs() > peak_impact.abs() {
                peak_impact = imp;
            }
        }

        for j in 0..n {
            let vj = rates[j];
            let dt_j = taus[j];
            let tj0 = times[j];
            let tj1 = times[j + 1];

            perm_cost += vj * f_rates[j] * (0.5 * dt_j * dt_j) * c_perm;
            trans_cost += vj * f_rates[j] * model.kernel.integral_2(dt_j) * c_trans;

            for k in 0..j {
                let fk = f_rates[k];
                let tk0 = times[k];
                let tk1 = times[k + 1];
                perm_cost += vj * fk * (dt_j * taus[k]) * c_perm;

                let i_trans = model.kernel.integral_2(tj1 - tk0)
                    - model.kernel.integral_2(tj1 - tk1)
                    - model.kernel.integral_2(tj0 - tk0)
                    + model.kernel.integral_2(tj0 - tk1);
                trans_cost += vj * fk * i_trans * c_trans;
            }
        }
    }

    if !(perm_cost + trans_cost).is_finite() || !impact_path.iter().all(|v| v.is_finite()) {
        return Err(TcaError::NumericalError("impact overflow".into()));
    }
    Ok(GatheralSimulation {
        times,
        terminal_impact: impact_path[n],
        impact_path,
        total_execution_cost: perm_cost + trans_cost,
        permanent_cost: perm_cost,
        transient_cost: trans_cost,
        peak_impact,
        no_dynamic_arbitrage: model.satisfies_no_dynamic_arbitrage(),
    })
}

/// Evaluates the exact post-trade price impact reversion curve at arbitrary post-completion offsets
/// `post_offsets` (each `>= 0` measured after `T = sum(taus)`).
pub fn gatheral_post_trade_reversion(
    model: &GatheralModel,
    trades: &[f64],
    taus: &[f64],
    post_offsets: &[f64],
) -> Result<Vec<f64>, TcaError> {
    model.validate()?;
    let n = trades.len();
    if n == 0 || taus.len() != n {
        return Err(TcaError::InvalidInput(
            "trades and taus must have equal non-zero length".into(),
        ));
    }
    let mut times = Vec::with_capacity(n + 1);
    let mut f_rates = Vec::with_capacity(n);
    let mut t_acc = 0.0;
    times.push(0.0);
    for k in 0..n {
        if !taus[k].is_finite() || !trades[k].is_finite() || taus[k] <= 0.0 {
            return Err(TcaError::InvalidInput("taus must be > 0".into()));
        }
        f_rates.push(model.instantaneous_impact(trades[k] / taus[k]));
        t_acc += taus[k];
        times.push(t_acc);
    }

    let c_perm = model.permanent_weight;
    let c_trans = 1.0 - c_perm;
    let mut curve = Vec::with_capacity(post_offsets.len());

    for &dt_post in post_offsets {
        if !dt_post.is_finite() || dt_post < 0.0 {
            return Err(TcaError::InvalidInput(
                "post_offsets must be finite and >= 0".into(),
            ));
        }
        let t_eval = t_acc + dt_post;
        let mut imp = 0.0;
        for k in 0..n {
            let trans_int = model.kernel.integral_1(t_eval - times[k])
                - model.kernel.integral_1(t_eval - times[k + 1]);
            imp += f_rates[k] * (c_perm * taus[k] + c_trans * trans_int);
        }
        if !imp.is_finite() {
            return Err(TcaError::NumericalError("reversion overflow".into()));
        }
        curve.push(imp);
    }
    Ok(curve)
}

/// Fitted parameters separating permanent vs. decaying temporary impact from an empirical post-trade
/// price reversion curve:
///   `I(t) = permanent_bps + temporary_bps * (1 + t / tau_0)^(-gamma)`
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReversionDecayParams {
    pub permanent_bps: f64,
    pub temporary_bps: f64,
    pub tau_0: f64,
    pub gamma: f64,
}

/// Separates empirical post-trade impact observations `(offset_s, impact_bps)` into permanent
/// asymptotic impact and power-law decaying temporary impact via Levenberg-Marquardt.
pub fn separate_temp_perm_impact(
    offsets_s: &[f64],
    observed_impact_bps: &[f64],
    max_iter: usize,
    tol: f64,
) -> Result<CalibrationResult<ReversionDecayParams>, TcaError> {
    let n = offsets_s.len();
    if n < 4 || observed_impact_bps.len() != n {
        return Err(TcaError::InvalidInput(
            "need at least 4 matched (offset_s, observed_impact_bps) points".into(),
        ));
    }
    for i in 0..n {
        if !offsets_s[i].is_finite() || offsets_s[i] < 0.0 || !observed_impact_bps[i].is_finite() {
            return Err(TcaError::InvalidInput(
                "offsets must be finite >= 0 and impacts finite".into(),
            ));
        }
    }

    if offsets_s.windows(2).any(|w| w[1] < w[0]) {
        return Err(TcaError::InvalidInput("offsets must be sorted".into()));
    }
    // Sensible data-driven initialization
    let i_start = observed_impact_bps[0];
    let i_end = observed_impact_bps[n - 1];
    let t_span = (offsets_s[n - 1] - offsets_s[0]).max(1.0);
    // Unconstrained coordinates: [perm, temp, ln(tau_0), ln(gamma)]
    let mut u = [
        i_end,
        (i_start - i_end).max(1e-3),
        (0.1 * t_span).ln(),
        0.5_f64.ln(),
    ];

    let decode = |v: &[f64; 4]| -> ReversionDecayParams {
        ReversionDecayParams {
            permanent_bps: v[0],
            temporary_bps: v[1],
            tau_0: v[2].clamp(-10.0, 15.0).exp(),
            gamma: v[3].clamp(-5.0, 4.0).exp(),
        }
    };

    let eval_sse = |v: &[f64; 4]| -> f64 {
        let p = decode(v);
        let mut sse = 0.0;
        for i in 0..n {
            let decay = (1.0 + offsets_s[i] / p.tau_0).powf(-p.gamma);
            let r = (p.permanent_bps + p.temporary_bps * decay) - observed_impact_bps[i];
            sse += r * r;
        }
        sse
    };

    if max_iter == 0 || !tol.is_finite() || tol <= 0.0 {
        return Err(TcaError::InvalidInput(
            "invalid iteration limit or tolerance".into(),
        ));
    }
    let mut damping = 1e-3_f64;
    let mut current_sse = eval_sse(&u);
    if !current_sse.is_finite() {
        return Err(TcaError::NumericalError("nonfinite initial loss".into()));
    }
    let mut converged = false;
    let mut iter_done = 0usize;

    for iter in 0..max_iter {
        iter_done = iter + 1;
        let p = decode(&u);
        let mut j = DMatrix::zeros(n, 4);
        let mut residual = DVector::zeros(n);
        for i in 0..n {
            let t = offsets_s[i];
            let base = 1.0 + t / p.tau_0;
            let decay = base.powf(-p.gamma);
            let pred = p.permanent_bps + p.temporary_bps * decay;
            let r = pred - observed_impact_bps[i];

            // d(decay)/d(ln tau_0) = gamma * decay * (t / tau_0) / (1 + t / tau_0)
            // d(decay)/d(ln gamma) = -gamma * decay * ln(1 + t / tau_0)
            let d_ln_tau0 = p.temporary_bps * p.gamma * decay * (t / p.tau_0) / base;
            let d_ln_gamma = -p.temporary_bps * p.gamma * decay * base.ln();
            let jac = [1.0, decay, d_ln_tau0, d_ln_gamma];

            residual[i] = r;
            for k in 0..4 {
                j[(i, k)] = jac[k];
            }
        }
        let (grad_inf, direction) = lm_direction::<4>(j, &residual)?;
        if grad_inf < tol {
            converged = true;
            break;
        }

        let mut accepted = false;
        for _ in 0..12 {
            let step = direction(damping);
            {
                let mut u_cand = u;
                let mut sn2 = 0.0;
                for k in 0..4 {
                    u_cand[k] += step[k];
                    sn2 += step[k] * step[k];
                }
                let cand_sse = eval_sse(&u_cand);
                if cand_sse < current_sse {
                    let rel_improv = (current_sse - cand_sse) / (current_sse + 1e-15);
                    u = u_cand;
                    current_sse = cand_sse;
                    damping = (damping * 0.3).max(1e-12);
                    accepted = true;
                    if rel_improv < tol * 1e-2 || sn2.sqrt() < tol {
                        converged = true;
                    }
                    break;
                }
            }
            damping = (damping * 5.0).min(1e12);
        }
        if converged || !accepted {
            break;
        }
    }

    let p = decode(&u);
    let y_mean: f64 = observed_impact_bps.iter().sum::<f64>() / (n as f64);
    let mut sst = 0.0;
    let mut sae = 0.0;
    for i in 0..n {
        let pred =
            p.permanent_bps + p.temporary_bps * (1.0 + offsets_s[i] / p.tau_0).powf(-p.gamma);
        sae += (pred - observed_impact_bps[i]).abs();
        let dy = observed_impact_bps[i] - y_mean;
        sst += dy * dy;
    }

    if sst == 0.0 {
        return Err(TcaError::InvalidInput("constant response".into()));
    }
    Ok(CalibrationResult {
        params: p,
        iterations: iter_done,
        converged,
        sse: current_sse,
        rmse_bps: (current_sse / (n as f64)).sqrt(),
        mae_bps: sae / (n as f64),
        r_squared: 1.0 - current_sse / sst,
    })
}
