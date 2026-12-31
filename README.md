# tca-rs

Institutional pre-trade and post-trade Transaction Cost Analysis (TCA), Perold Implementation Shortfall attribution, Almgren-Chriss optimal execution, nonlinear market impact calibration, and venue toxicity analytics in zero-dependency Rust.

## Scope

`tca-rs` replaces proprietary institutional execution analytics suites (Bloomberg BTCA/TCA, Virtu ITG, Abel Noser, BestX) with an auditable, zero-dependency Rust workspace covering four core domains:

1. **Perold (1988) Implementation Shortfall Decomposition (`tca_core::shortfall`)**
   - Exact four-way conservation across parent orders and child fill schedules (full fills, partial fills, and zero fills):
     $$\text{IS}_{\$} = \text{Delay} + \text{Execution} + \text{Opportunity} + \text{Explicit}$$
     $$\text{IS}_{\$} = s \cdot Q(\bar{P} - P_0) + s \cdot (X - Q)(P_{\text{end}} - P_0) + C_{\text{exp}} \equiv \text{Paper P\&L} - \text{Actual P\&L}$$
   - Execution sub-decomposition into effective half-spread liquidity capture $\sum_i s q_i (p_i - m_i)$ and intra-horizon price impact/drift $\sum_i s q_i (m_i - P_{\text{arr}})$.
   - Full-order delay $s X (P_{\text{arr}} - P_0)$ plus arrival-based opportunity cost $s(X - Q)(P_{\text{end}} - P_{\text{arr}})$.
   - Notional-weighted portfolio blotter aggregation with Buy/Sell attribution and conservation residual diagnostics.

2. **Almgren-Chriss (2000/2001) Optimal Liquidation & Frontier (`tca_core::almgren_chriss`)**
   - Overflow-free discrete-time closed-form holdings $x_j$ and trade lists $n_k = x_{k-1} - x_k$ using exponential-ratio evaluation (stable across all $\kappa T \in [0, \infty)$ without `sinh` overflow) and cancellation-free $\operatorname{acosh}(1 + u) = \ln(1 + u + \sqrt{2u + u^2})$.
   - Exact discrete closed-form $(E(x), V(x))$ equations alongside continuous-time analytical limits.
   - Mean-variance efficient frontier sweeps across risk aversion $\lambda$, plus safeguarded monotonic root-finding (`solve_lambda_for_target_variance`) for target variance $V^*$.
   - General time-varying / intraday U-shaped volume-and-volatility Almgren-Chriss solver (`solve_time_varying_almgren_chriss`) using an exact $O(N)$ symmetric positive-definite tridiagonal Thomas solver.

3. **Nonlinear Square-Root Market Impact Calibration (`tca_core::impact`)**
   - Canonical square-root law ($I_{\text{bps}} = Y \sigma (Q / \text{ADV})^\delta \times 10^4$) with temporary/permanent split.
   - Kissell-Glantz I-Star ($I^* = a_1 (Q/\text{ADV})^{a_2} \sigma^{a_3}$, $\text{MI} = I^*(b_1 \text{POV}^{a_4} + (1 - b_1))$) with analytical-Jacobian damped Levenberg-Marquardt nonlinear least-squares calibration (`calibrate_kissell_istar`) enforcing positivity and $b_1 \in (0, 1)$ via unconstrained log/logit reparameterization.
   - Gatheral (2010) transient decay propagator model ($G(\tau) = c_{\text{perm}} + (1 - c_{\text{perm}}) K(\tau)$ for power-law $(1 + \tau/\tau_0)^{-\gamma}$ and exponential $e^{-\rho \tau}$ kernels) with exact closed-form first and second antiderivatives, $O(N)$ precomputed lag-table acceleration on uniform grids, Gatheral No-Dynamic-Arbitrage check ($\delta + \gamma \ge 1$), post-trade reversion paths, and Levenberg-Marquardt temporary-vs-permanent decay separation (`separate_temp_perm_impact`).

4. **Execution Benchmarks, Post-Trade Reversion & Venue Toxicity (`tca_core::benchmarks`)**
   - Six institutional benchmarks with signed currency and basis-point slippage: Arrival, Full-Day VWAP, Interval-VWAP, duration-weighted TWAP, continuous interpolated Participation-Weighted Price (PWP), and Market-on-Close (MOC).
   - SEC Rule 605 effective spread, quoted spread, $E/Q$ ratio, price improvement rate, realized spread, and multi-horizon markouts verifying the exact microstructure identity $\text{ES} \equiv \text{RS}(\Delta t) + 2 \cdot \text{MO}(\Delta t)$.
   - Per-venue execution quality and toxicity analytics (volume share, effective/quoted spread, short/long markouts, fee/rebate bps, all-in net cost, and toxicity index).

## Workspace Architecture

```text
tca-rs/
├── Cargo.toml                         # Rust 2024 workspace (zero external crate dependencies)
├── crates/
│   ├── tca-core/
│   │   ├── src/
│   │   │   ├── lib.rs                 # Public API exports
│   │   │   ├── types.rs               # Side, ParentOrder, ChildFill, MarketBar, TcaError
│   │   │   ├── shortfall.rs           # Perold (1988) IS decomposition & portfolio aggregation
│   │   │   ├── almgren_chriss.rs      # Discrete, continuous, frontier, target-V, and Thomas solvers
│   │   │   ├── impact.rs              # Square-root, Kissell-Glantz I-Star LM, Gatheral (2010)
│   │   │   └── benchmarks.rs          # Arrival/VWAP/IVWAP/TWAP/PWP/MOC, markouts, venue toxicity
│   │   └── tests/tca_integration.rs   # Analytical identity, convergence, and recovery test suite
│   └── tca-cli/
│       └── src/main.rs                # CLI (`demo`, `ac`, `bench`)
├── benchmarks/
│   ├── reference.c                    # Independent Clang -O3 C99 reference kernels
│   ├── check.py                       # Independent Python/NumPy verifier & benchmark harness
│   └── results.json                   # Measured same-host timings and checksum parity receipts
├── docs/CODEBASE_LEDGER.md            # Module map, invariants, and verification ledger
└── scripts/verify.sh                  # Full local CI gate script
```

## Quick Start

### Build and Verify Locally

```bash
./scripts/verify.sh
```

### CLI Usage

```bash
# Run end-to-end Perold IS, 6 benchmarks, markouts, and venue toxicity demo
cargo run --release -- demo

# Compute a 5-step Almgren-Chriss optimal liquidation schedule
cargo run --release -- ac --shares 1000000 --horizon 5 --steps 5 --lambda 1e-6

# Run the 3-workload release benchmark kernel (JSON output)
cargo run --release -- bench --iterations 9
```

### Library Usage

```rust
use tca_core::*;

let params = AlmgrenChrissParams {
    shares: 1_000_000.0,
    horizon: 5.0,
    steps: 5,
    sigma: 0.95,
    gamma: 2.5e-7,
    eta: 2.5e-6,
    epsilon: 0.0625,
};
let traj = solve_almgren_chriss(&params, 1e-6).unwrap();
let target = solve_lambda_for_target_variance(&params, 0.35 * solve_almgren_chriss(&params, 0.0).unwrap().variance).unwrap();
```

## Measured Benchmarks & Numerical Parity

Measured on the same host (`Apple M5 Max`, arm64, Darwin 27.3.0, `rustc 1.98.1`, `Apple clang 21.0.0 -O3`, Python `3.12.14`, NumPy `2.5.3`) across 9 timed iterations after warmup. Source of truth: [`benchmarks/results.json`](benchmarks/results.json).

| Workload | Description | Rust Median | Clang `-O3` Median | Python/NumPy Median | Rust vs Python/NumPy | Rel. Error (Rust vs C / Py) |
|---|---|---:|---:|---:|---:|---:|
| `perold_blotter_tca` | 2,000 orders x 25 fills (50,000 fills): Perold IS + 6 benchmarks + 4-venue toxicity | **6.05 ms** | 0.70 ms | 23.25 ms | **3.84x** | `0.00e+00` / `3.15e-14` |
| `almgren_chriss_frontier` | 2,000 frontier trajectories (780,000 nodes) + 500 time-varying Thomas solves ($N=390$) | **12.38 ms** | 7.65 ms | 96.00 ms | **7.76x** | `0.00e+00` / `3.43e-14` |
| `impact_gatheral_kissell` | 120 Gatheral 2010 $O(N^2)$ schedules ($N=120$) + 100 Kissell I-Star LM calibrations ($n=300$) | **5.87 ms** | 20.93 ms | 43.96 ms | **7.49x** | `5.04e-13` / `2.11e-13` |

Notes on C `-O3` comparison:
- On `impact_gatheral_kissell`, Rust runs **3.56x faster** than the direct C reference because `simulate_gatheral_schedule` automatically detects uniform interval spacing and replaces $O(N^2)$ `pow` evaluations with an exact $O(N)$ precomputed lag-difference table while preserving IEEE-754 parity (`5.04e-13`).
- On `perold_blotter_tca` and `almgren_chriss_frontier`, `tca-cli` exercises the full library API (allocating typed `ParentOrder`, `ChildFill`, `String` venue keys, `BTreeMap` aggregation, and full trajectory vectors), whereas `benchmarks/reference.c` accumulates directly into stack arrays with integer venue indices `0..3` and skips trajectory vector materialization.

## Honest Limitations

- **Single-asset execution trajectories**: `almgren_chriss` models single-asset liquidation and time-varying intraday liquidity/volatility curves; multi-asset correlated basket optimization with cross-impact matrices is not yet implemented.
- **Synchronous tape model**: Markout lookups use last-observation-carried-forward (`lookup_mid_at`) on a sorted `MarketBar` slice; nanosecond L3 order-book reconstruction, auction imbalances, and cross-venue clock skew adjustments are outside scope.
- **Local deterministic optimization**: Levenberg-Marquardt calibration (`calibrate_kissell_istar`, `separate_temp_perm_impact`) converges to a local least-squares minimum from the supplied starting point; multi-start global search is left to callers when fitting severely collinear empirical blotters.
- **CLI data ingestion**: The CLI ships with analytical subcommands (`demo`, `ac`, `bench`) and zero external dependencies; CSV/Parquet blotter ingestion is intended to be wired at the caller layer using `tca-core`.

## License

MIT. See [`LICENSE`](LICENSE).
