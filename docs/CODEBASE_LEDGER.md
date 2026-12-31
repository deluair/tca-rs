# Codebase Ledger (`tca-rs`)

## Module Map

| Path | Responsibility | External Deps |
|---|---|---|
| `crates/tca-core/src/types.rs` | `Side`, `ParentOrder`, `ChildFill`, `MarketBar`, `TcaError`, input validators, signed slippage helpers | None (`std` only) |
| `crates/tca-core/src/shortfall.rs` | Perold (1988) 4-way & 5-way Implementation Shortfall decomposition, Paper vs. Actual P&L, portfolio aggregation | None |
| `crates/tca-core/src/almgren_chriss.rs` | Discrete & continuous Almgren-Chriss (2000/2001), overflow-free `sinh` ratios, closed-form `(E, V)`, log-space frontier sweep, target-variance bisection solver, $O(N)$ Thomas tridiagonal solver for time-varying profiles | None |
| `crates/tca-core/src/impact.rs` | Square-root law, Kissell-Glantz I-Star (`I*`) + analytical-Jacobian damped Levenberg-Marquardt calibration, Gatheral (2010) power-law/exponential propagator with exact double-integral execution cost, NDA check, post-trade reversion, LM temp/perm separation | None |
| `crates/tca-core/src/benchmarks.rs` | Arrival, Full-Day VWAP, Interval-VWAP, duration-weighted TWAP, continuous interpolated PWP, MOC, SEC Rule 605 effective/realized spreads, multi-horizon markouts/reversion, per-venue toxicity analytics | None |
| `crates/tca-core/tests/tca_integration.rs` | 6 analytical, convergence, parameter-recovery, and edge-case integration tests | `tca-core` |
| `crates/tca-cli/src/main.rs` | `tca` binary (`demo`, `ac`, `bench`) | `tca-core` |
| `benchmarks/reference.c` | Independent C99 (`clang -O3 -lm`) reference implementation of all 3 benchmark workloads | `libc`, `libm` |
| `benchmarks/check.py` | Independent Python/NumPy reference implementation, parity verifier, and `benchmarks/results.json` generator | `numpy` |
| `scripts/verify.sh` | Executable 6-gate local CI verification script | `cargo`, `clang`, `python3`+`numpy` |

## Verified Mathematical Invariants

1. **Perold Conservation Identity**: `total_shortfall == paper_pnl - actual_pnl == delay_cost + execution_cost + opportunity_cost + explicit_cost` (residual `< 1e-9` in currency, `< 1e-12` in bps), `spread_cost + market_impact_drift == execution_cost`, and `full_order_delay_cost + arrival_opportunity_cost == delay_cost + opportunity_cost`.
2. **Almgren-Chriss Discrete Exactness**:
   - Trajectory sum `sum(n_k) == X` and `n_k == x_{k-1} - x_k` across `lambda in [0, 1e10]`.
   - Direct trajectory summation matches closed-form Eq. 18-19 (`closed_form_ev`) to relative tolerance `< 1e-10`.
   - $O(N)$ Thomas tridiagonal solver (`solve_time_varying_almgren_chriss`) matches uniform closed-form `solve_almgren_chriss` to `< 1e-11`.
   - Euler-Maclaurin discrete-to-continuous limit: `V_discrete + 0.5 * sigma^2 * X^2 * tau == V_continuous + O(tau^2)` verified to `< 1e-4` at `N = 2,000` and `N = 10,000`.
3. **Gatheral (2010) Analytical Integrals**:
   - Linear permanent limit (`c_perm = 1, delta = 1`) is path-independent and equals `0.5 * gamma * X^2` to `1e-12`.
   - Exact closed-form double integrals (`integral_1`, `integral_2`, including smooth `gamma = 1` and `gamma = 2` limits) agree with fine midpoint quadrature across PowerLaw and Exponential kernels.
   - Uniform-grid $O(N)$ precomputed lag table produces identical checksums (`5.04e-13`) to the direct $O(N^2)$ C reference.
4. **Kissell-Glantz I-Star Recovery**: Levenberg-Marquardt recovers all 5 noiseless parameters `(a1, a2, a3, b1, a4)` to `< 1e-6` relative error (`RMSE < 1e-7 bps`).
5. **SEC Rule 605 Spread Identity**: `effective_spread_bps == realized_spread_bps(dt) + 2 * markout_bps(dt)` verified to `< 1e-10` across all horizons.

## Verification Receipts

- `./scripts/verify.sh`: 6/6 gates PASS (`RUSTFLAGS="-D warnings"`, Mach-O ad-hoc codesigned, zero GitHub Actions workflows, zero placeholders).
- `cargo test --release`: 6/6 integration tests PASS in 0.06s.
- `benchmarks/results.json` (9 runs, Apple M5 Max):
  - `perold_blotter_tca`: Rust `6.0515 ms` | C `-O3` `0.6960 ms` | Python/NumPy `23.2476 ms` (`parity_ok: true`, `rel_err R/C = 0.0`, `R/Py = 3.15e-14`)
  - `almgren_chriss_frontier`: Rust `12.3777 ms` | C `-O3` `7.6490 ms` | Python/NumPy `96.0022 ms` (`parity_ok: true`, `rel_err R/C = 0.0`, `R/Py = 3.43e-14`)
  - `impact_gatheral_kissell`: Rust `5.8708 ms` | C `-O3` `20.9260 ms` | Python/NumPy `43.9603 ms` (`parity_ok: true`, `rel_err R/C = 5.04e-13`, `R/Py = 2.11e-13`)
