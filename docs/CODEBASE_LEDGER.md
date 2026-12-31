# tca-rs codebase ledger

## Verified 2026-12-30 (America/New_York)

The release workspace contains `tca-core` and the `tca` executable. The release profile uses optimization level 3, fat LTO and one code generation unit. The local gate adds native CPU targeting. Source dates and checksums are in [the manifest](../data/MANIFEST.md). [The receipt](../benchmarks/results.json) uses UTC.

| Module under `crates/tca-core/src` | Contract and verification |
|---|---|
| `types.rs`, `shortfall.rs` | Buy costs use positive sign. Fill quantities are positive and fees may include rebates. Parent chronology and overfill checks are shared. The existing mirrored buy/sell integration case verifies paper less actual P&L, the four components, spread plus drift and alternative full-order delay. |
| `benchmarks.rs` | Sorted seconds, inclusive VWAP endpoints, fractional PWP boundary. TWAP integrates the price held at the left edge and stops at the right edge. Markouts use quote midpoints and reject uncovered horizons. Venue keys are borrowed during aggregation. Effective spread equals realized spread plus twice signed markout. |
| `almgren_chriss.rs` | Scalar frontier moments use geometric sums and a small-argument expansion without materializing trajectories. The time-varying Thomas system charges post-trade holdings the variance of that interval. The integration suite compares uniform profiles, trajectory sums, target variance and the continuous limit. |
| `impact.rs` | I-Star and decay LM steps use column-scaled undamped Jacobian SVD, including a rank check before damping. Exponential schedules carry two states in linear time. Uniform power-law grids reuse lag integrals but still require quadratic convolution. The suite checks quadrature, permanent impact, reversion and I-Star recovery. |
| `empirical.rs` | CSV, gzip and JSON readers use csv, flate2 and serde. Milliseconds and signed aggressor quantities are stored in separate columns. Trade-price markouts exclude censored rows. Decay lookup covers millisecond gaps below 2048, with direct exponential fallback. Batched liquidation uses 256-row blocks and scoped threads. |
| `inference.rs` | nalgebra SVD regression with intercept, slope, leverage, condition number and residual diagnostics. CRV2 uses the inverse square root of the cluster leverage adjustment. CRV3 uses deletion differences around the full-sample estimate with factor (G−1)/G. rand supplies reproducible pairs draws. |

## Resolved 2026-12-30

- The original benchmark used generated orders, different output materialization in C and Rust, and unequal propagator work. Replaced all timed generators with measured trade and equity inputs. Removed the generated CLI demo and silent numeric flag fallbacks. The CLI accepts individual schedules and portfolios, distinguishes auction prices from last-trade proxies and exposes empirical fits.
- The old irregular TWAP test assigned an extra 100 seconds to the final observation. The corrected integral is (300 × 100 + 100 × 104) / 400 = 101. Endpoints, NaN intervals, fill windows and unavailable future observations now have explicit handling.
- The shifted power kernel is bounded at zero. For equal quantity Q bought at rate a then sold at b > a, the constant-kernel cost is κ Q² (b^(δ−1) − a^(δ−1)) / 2. For δ < 1 it is negative and the sign persists as durations shrink with a fixed rate ratio. The exponent screen is separate from the bounded-kernel no-arbitrage result. The existing integration case now checks both.
- The prior zero-variance solver substituted an arbitrary large risk aversion. A strictly positive TWAP variance with a zero target now returns an error. The two-point log sweep includes the maximum. Near-zero decay integrals use series and expm1 evaluations.
- Zero hosted workflows. The local verifier checks ignored and tracked paths, source hygiene, rustfmt on library and CLI sources, Clippy, the native release binary, the six existing integration cases, CLI smoke runs, source hashes, inference and numerical parity.

## Verification evidence and limits

- Compared all 330,652 staged returns and column names to the source value-weighted section. The daily Binance ZIP matched the exchange digest and the selected 200,000 IDs were consecutive. Independently summed BTC volume and VWAP with decimal arithmetic.
- Replayed the existing partial-fill case through the individual and portfolio JSON paths and checked its unfilled outcome. Read a JSON extract of the first 1,000 trades with a missing record and confirmed the skipped count.
- `benchmarks/check.py` checks HC0–HC3, CRV1 and Bartlett HAC against statsmodels. It verifies CRV2 against dense cluster eigensystems and CRV3 against deleted-cluster refits. Bootstrap uncertainty has a positivity check only. The timing harness uses NumPy search, SciPy banded solving and NumPy backward induction plus independent Clang C99 kernels. Each vector component must agree within absolute 1e-10. All timings exclude input preparation. Rscript was unavailable.
- The public trade slice has no institutional decisions, fees, quotes or cross-venue labels. No empirical parent execution, venue ranking or causal interpretation is supported. The panel supplies historical variance only. The proprietary products were not run. Thread scheduling can reverse close sub-millisecond results.
