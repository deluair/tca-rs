# tca-rs

Rust library and CLI for implementation shortfall, optimal liquidation, market impact and execution quality. The two bundled datasets answer different questions. Trades show how prices moved after aggressive orders. Industry returns provide historical volatility inputs for a liquidation model.

## Empirical results

The [data manifest](data/MANIFEST.md) records the source archives, transformations and SHA-256 hashes. [Measured results](benchmarks/results.json) include the estimates, reference comparisons and individual timings.

### BTCUSDT spot trades

The first 200,000 [Binance aggregate trades](https://data.binance.vision/data/spot/daily/aggTrades/BTCUSDT/BTCUSDT-aggTrades-2024-01-01.zip) on 2024-01-01 cover 00:00:00 through 06:36:51.105 UTC. Volume was **5,789.70960 BTC** at a VWAP of **42,442.798071 USDT/BTC**.

| Horizon | Eligible trades | Quantity-weighted signed price change (bps) |
|---|---:|---:|
| 1 second | 199,795 | +0.697017 |
| 10 seconds | 198,927 | +1.019636 |
| 60 seconds | 198,212 | +1.199920 |

A positive value means the last trade at or before the horizon moved in the aggressor's direction relative to its execution price. Each horizon excludes trades too close to the sample end. Ties use the final record at that millisecond. The tape contains no quotes or parent-order decisions. These are trade-price markouts, with bid-ask bounce and selection effects. They cannot establish causal impact or institutional shortfall.

For each interior UTC minute, regress the close-to-close return in bps on an intercept and the signed square root of net aggressive BTC. The prior minute supplies the first reference close. The final incomplete minute is excluded.

| Minutes | Slope (bps/√BTC) | HC3 SE | Bartlett HAC SE, 5 lags | R² |
|---:|---:|---:|---:|---:|
| 395 | 1.199447 | 0.064875 | 0.072867 | 0.562480 |

The slope measures contemporaneous association within this slice. Seven UTC hour groups give little support for cluster asymptotics. The pairs bootstrap assumes independent observations and does not preserve serial dependence.

### Equity portfolio execution risk

The [Kenneth French 49-industry panel](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html) has 6,748 trading dates from 2000-01-03 to 2026-10-30. The mean of 329,721 overlapping 20-session sample standard deviations is **1.439774% daily**. Each return series contributes 6,729 windows.

The 32-period discrete Almgren-Chriss exercise minimizes the sum of squared trade fractions plus a penalty on squared post-trade inventory fractions. The penalty equals the scale below times each window's daily return variance. The scale absorbs the time step, risk aversion and liquidity units. These are sensitivity scenarios with unit initial inventory. No liquidity parameters were estimated from returns.

| Risk scale | Mean initial trade | Mean sum of squared trade fractions | Mean sum of squared holdings |
|---:|---:|---:|---:|
| 1 | 3.3974% | 0.031407 | 9.807051 |
| 10 | 5.1768% | 0.035484 | 7.964373 |
| 100 | 13.1217% | 0.073033 | 3.791460 |

## Same-host benchmarks

<!-- timing-start -->
Apple M5 Max, macOS-27.3.1-arm64-arm-64bit. rustc 1.98.1, Apple clang version 21.0.0, Python 3.12.14, NumPy 2.6.0, SciPy 1.18.1. Median of 9 runs after one warmup.

| Kernel | Rust ms | Clang ms | Python ms | vs Clang | vs Python | Max abs Δ C | Max abs Δ Python |
|---|---:|---:|---:|---:|---:|---:|---:|
| markout | 0.2764 | 0.2810 | 5.4982 | 1.02× | 19.89× | 1.665e-15 | 1.181e-13 |
| pressure | 0.2647 | 0.3290 | 4.5265 | 1.24× | 17.10× | 0.000e+00 | 2.096e-13 |
| frontier | 1.2793 | 1.8520 | 49.0854 | 1.45× | 38.37× | 2.665e-14 | 3.553e-15 |

Independent repeat with the same data, code and flags.

| Kernel | Rust ms | Clang ms | Python ms | vs Clang | vs Python | Max abs Δ C | Max abs Δ Python |
|---|---:|---:|---:|---:|---:|---:|---:|
| markout | 0.3548 | 0.2850 | 5.1826 | 0.80× | 14.61× | 1.665e-15 | 1.181e-13 |
| pressure | 0.2566 | 0.3240 | 4.3868 | 1.26× | 17.09× | 0.000e+00 | 2.096e-13 |
| frontier | 1.2575 | 1.8750 | 48.4758 | 1.49× | 38.55× | 2.665e-14 | 3.553e-15 |
<!-- timing-end -->

Rust led Clang on pressure and frontier in both measurements. The markout lead reversed in the repeat. Speedup is reference median divided by Rust median. Errors are the largest **absolute** differences across all components of each checksum vector. The local gate requires each difference to be at most `1e-10`. Rscript was absent from PATH on the measurement host. No vendor terminal or Stata timing was measured.

- **markout** computes all three signed markouts above. Rust shares volume and price calculations across horizons, C advances a separate cursor per horizon, and NumPy uses vectorized binary searches.
- **pressure** applies signed square-root size impulses to an exponentially decaying state with a 10-second half-life. The checksums are terminal and root-mean-square states in √BTC. Rust caches common millisecond decays inside the timed kernel, C evaluates the exponential directly, and SciPy solves the equivalent bidiagonal system. This is an unscaled flow statistic.
- **frontier** evaluates 989,163 liquidation scenarios and compares all nine means in the equity table. Rust joins equal-length subpaths by doubling and differentiates the optimal loss to recover exposure. The independent C and NumPy references use backward induction one period at a time.

Rust and C use eight workers for markouts and frontiers and one for the sequential pressure calculation. Worker startup and reductions are timed. Python uses vectorized NumPy and SciPy on one process. Parsing, rolling variance preparation, process launch and output serialization are excluded. Rust uses native CPU targeting, fat LTO and one codegen unit. Clang uses `-O3 -mcpu=native` on Arm with contraction disabled. Sub-millisecond results can change with scheduling and load.

## Use

From the repository root with a current stable Rust toolchain, run

```sh
cargo build --release --locked
target/release/tca tape data/btc.csv.gz
target/release/tca fit data/btc.csv.gz hac
target/release/tca ac --shares 1000000 --horizon 5 --steps 5 --lambda 1e-6
target/release/tca bench --iterations 9 data/btc.csv.gz data/ff49.csv.gz
```

`tape` and `fit` read CSV with headers or JSON arrays, optionally gzip compressed. Use `timestamp_ms` (nondecreasing Unix milliseconds), `price`, `qty` and `side` (aggressor buy or sell). CSV blanks, NA, N/A, NaN, null and dots, or missing/null JSON fields, drop that observation. `tape` reports the skipped count. Invalid numbers, nonpositive prices or sizes and backward timestamps fail. Panel CSV starts with a strictly increasing numeric `date` followed by decimal return columns. Incomplete rolling windows are excluded.

`fit` accepts `hc0` through `hc3`, `crv1` through `crv3` (UTC hour), `hac` (Bartlett, five lags) or `bootstrap` (999 pairs draws, seed 42). These standard errors apply to the slope. The library accepts custom cluster labels, lag count, bootstrap size and seed. For square-root order calibration pass `10000 × daily_volatility × sqrt(quantity / ADV)` and measured impact in bps to [fit_impact](crates/tca-core/src/inference.rs).

### Parent and child schedules

Run `target/release/tca analyze orders.json` on an object or array of objects with unique parent IDs. Arrays return per-order details and a decision-notional-weighted portfolio summary. See [input types](crates/tca-core/src/types.rs) for the field definitions.

| JSON key | Contents |
|---|---|
| `order` | `order_id`, `side`, `target_qty`, `decision_price`, `arrival_price`, `close_price`, `decision_time_s`, `arrival_time_s`, `end_time_s`, `adv`, `daily_volatility` |
| `fills` | Array of `timestamp_s`, `qty`, `price`, `venue`, `commission`, `fee`, `mid_at_fill`, `spread_at_fill`. Empty means unfilled. |
| `bars` | Optional ordered array of `timestamp_s`, `price`, `volume`, `mid`. Supply the whole session for full-day VWAP. |
| `pwp_rate`, `auction_price`, `horizons_s` | Optional participation fraction (default 0.20), official closing auction price and increasing markout offsets in seconds. Venue metrics use the first and last offsets. |

Use consistent currency, quantities and seconds within a schedule. Positive slippage means cost. Fees can include negative rebates. Perold shortfall equals paper P&L less actual P&L. Delay and execution apply to filled quantity, opportunity cost to remaining quantity versus the decision price, and commissions and fees enter once. Fill times must lie within the active window.

With fills and bars the report includes arrival, full-session and interval VWAP, duration-weighted TWAP, fractional-boundary PWP and MOC. TWAP holds the price prevailing at the start until the next observation. PWP uses available volume if the desired participation window exceeds the tape. MOC falls back to a labelled last-trade proxy. Midpoint markouts require tape coverage through the requested horizon. Spread and venue diagnostics do not constitute a regulatory report.

### Model boundaries

[Almgren-Chriss](crates/tca-core/src/almgren_chriss.rs) supports single-asset discrete and continuous solutions, frontiers, target variance and a time-varying tridiagonal solve. Cross-asset impact is outside scope. [Impact models](crates/tca-core/src/impact.rs) include square-root, Kissell-Glantz I-Star, exponential and shifted power-law propagators and temporary/permanent reversion fits. Nonlinear fits are local and return convergence diagnostics. Damping cannot identify a singular design. For bounded kernels the unshifted power-law exponent screen alone cannot establish absence of price manipulation.

## Local verification

Install Clang, rustfmt, Clippy and Python 3.12 with NumPy, SciPy, pandas and statsmodels. Set `PYTHON_BIN` to select an interpreter. Run `./scripts/verify.sh` for the release build, integration suite, CLI checks, data verification, independent regression checks and benchmarks. Fresh results go to `target/results.json`. Use `RECORD=1 ./scripts/verify.sh` to replace the tracked receipt and regenerate its timing table. Verification runs locally.

[MIT license](LICENSE) for the code. Dataset provenance is documented separately in the [manifest](data/MANIFEST.md).
