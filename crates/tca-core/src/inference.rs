//! Slope inference for impact in bps on a supplied square-root exposure.
use crate::TcaError;
use nalgebra::{DMatrix, DVector, Matrix2, Vector2};
use rand::{Rng, SeedableRng, rngs::StdRng};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy)]
pub enum Covariance<'a> {
    HC0,
    HC1,
    HC2,
    HC3,
    CRV1(&'a [u64]),
    CRV2(&'a [u64]),
    CRV3(&'a [u64]),
    Bartlett(usize),
    Pairs { draws: usize, seed: u64 },
}

#[derive(Debug, serde::Serialize)]
pub struct ImpactFit {
    pub n: usize,
    pub intercept_bps: f64,
    pub slope: f64,
    pub slope_se: f64,
    pub r_squared: f64,
    pub rmse_bps: f64,
    pub max_leverage: f64,
    pub condition_number: f64,
}

fn invalid(msg: &str) -> TcaError {
    TcaError::InvalidInput(msg.into())
}

/// Fit y = intercept + slope * exposure. For order impact use
/// exposure = 10000 * sigma * sqrt(Q/ADV). HAC lags follow input order.
pub fn fit_impact(exposure: &[f64], y: &[f64], cov: Covariance<'_>) -> Result<ImpactFit, TcaError> {
    let n = y.len();
    let nf = n as f64;
    if n < 3 || exposure.len() != n || !exposure.iter().chain(y).all(|v| v.is_finite()) {
        return Err(invalid("need at least three matched finite observations"));
    }
    let x = DMatrix::from_fn(n, 2, |i, j| if j == 0 { 1.0 } else { exposure[i] });
    let svd = x
        .try_svd(true, true, f64::EPSILON, 1000)
        .ok_or_else(|| invalid("impact SVD failed"))?;
    let d = &svd.singular_values;
    if d[1] <= nf * f64::EPSILON * d[0] {
        return Err(invalid("rank deficient impact design"));
    }
    let beta = svd
        .solve(&DVector::from_column_slice(y), 0.0)
        .map_err(invalid)?;
    let u = svd.u.as_ref().unwrap();
    let vt = svd.v_t.as_ref().unwrap();
    // Orthonormal design coordinates. The slope row of V D^-1 maps scores back.
    let slope = Vector2::new(vt[(0, 1)] / d[0], vt[(1, 1)] / d[1]);
    let mut score = Vec::with_capacity(n);
    let mut max_leverage = 0.0_f64;
    let mean = y.iter().sum::<f64>() / nf;
    let (mut sse, mut tss) = (0.0, 0.0);
    for i in 0..n {
        let row = Vector2::new(u[(i, 0)], u[(i, 1)]);
        let e = y[i] - beta[0] - beta[1] * exposure[i];
        max_leverage = max_leverage.max(row.norm_squared());
        score.push(slope.dot(&row) * e);
        sse += e * e;
        tss += (y[i] - mean).powi(2);
    }
    if tss == 0.0 || y.iter().all(|v| *v == y[0]) {
        return Err(invalid("constant impact response"));
    }
    use Covariance::*;
    let variance = match cov {
        HC0 | HC1 | HC2 | HC3 => {
            let mut v = 0.0;
            for (i, s) in score.iter().enumerate() {
                let gap = 1.0 - u.row(i).norm_squared();
                if matches!(cov, HC2 | HC3) && gap <= nf * f64::EPSILON {
                    return Err(invalid("unit leverage"));
                }
                v += s
                    * s
                    * match cov {
                        HC1 => nf / (nf - 2.0),
                        HC2 => 1.0 / gap,
                        HC3 => 1.0 / (gap * gap),
                        _ => 1.0,
                    };
            }
            v
        }
        Bartlett(lags) => {
            if lags >= n {
                return Err(invalid("HAC lag must be below sample size"));
            }
            let mut v = score.iter().map(|s| s * s).sum::<f64>();
            for k in 1..=lags {
                let cross = score[k..]
                    .iter()
                    .zip(&score)
                    .map(|(a, b)| a * b)
                    .sum::<f64>();
                v += 2.0 * (1.0 - k as f64 / (lags + 1) as f64) * cross;
            }
            v
        }
        CRV1(ids) | CRV2(ids) | CRV3(ids) => {
            if ids.len() != n {
                return Err(invalid("cluster labels must align with rows"));
            }
            let mut groups = BTreeMap::new();
            for (i, id) in ids.iter().enumerate() {
                let row = Vector2::new(u[(i, 0)], u[(i, 1)]);
                let (gram, sum) = groups
                    .entry(id)
                    .or_insert((Matrix2::zeros(), Vector2::zeros()));
                *gram += row * row.transpose();
                *sum += row * (y[i] - beta[0] - beta[1] * exposure[i]);
            }
            let g = groups.len() as f64;
            if g < 2.0 {
                return Err(invalid("need multiple clusters"));
            }
            let mut v = 0.0;
            for (gram, sum) in groups.values() {
                // U_g' (I-U_g U_g')^-a = (I-U_g' U_g)^-a U_g'.
                let adj = if matches!(cov, CRV1(_)) {
                    *sum
                } else {
                    let eig = (Matrix2::<f64>::identity() - gram).symmetric_eigen();
                    if eig.eigenvalues.min() <= nf * f64::EPSILON {
                        return Err(invalid("singular leave-cluster-out design"));
                    }
                    let power = if matches!(cov, CRV2(_)) { -0.5 } else { -1.0 };
                    let weights = eig.eigenvalues.map(|v| v.powf(power));
                    eig.eigenvectors * weights.component_mul(&(eig.eigenvectors.transpose() * sum))
                };
                v += slope.dot(&adj).powi(2);
            }
            v * match cov {
                CRV1(_) => g / (g - 1.0) * (nf - 1.0) / (nf - 2.0),
                CRV3(_) => (g - 1.0) / g,
                _ => 1.0,
            }
        }
        Pairs { draws, seed } => {
            if draws < 2 {
                return Err(invalid("need at least two bootstrap draws"));
            }
            let mut rng = StdRng::seed_from_u64(seed);
            let (mut avg, mut ss) = (0.0, 0.0);
            for r in 1..=draws {
                let (mut mx, mut my, mut xx, mut xy) = (0.0, 0.0, 0.0, 0.0);
                for t in 1..=n {
                    let i = rng.random_range(0..n);
                    let dx = exposure[i] - mx;
                    mx += dx / t as f64;
                    my += (y[i] - my) / t as f64;
                    xx += dx * (exposure[i] - mx);
                    xy += dx * (y[i] - my);
                }
                if xx <= 0.0 {
                    return Err(invalid("rank deficient bootstrap draw"));
                }
                let b = xy / xx;
                let delta = b - avg;
                avg += delta / r as f64;
                ss += delta * (b - avg);
            }
            ss / (draws - 1) as f64
        }
    };
    if !variance.is_finite() || variance < 0.0 || !sse.is_finite() || !tss.is_finite() {
        return Err(invalid("unrepresentable impact moments"));
    }
    Ok(ImpactFit {
        n,
        intercept_bps: beta[0],
        slope: beta[1],
        slope_se: variance.sqrt(),
        r_squared: 1.0 - sse / tss,
        rmse_bps: (sse / nf).sqrt(),
        max_leverage,
        condition_number: d[0] / d[1],
    })
}
