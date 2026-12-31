use std::env;
use std::process;
use std::time::Instant;

use tca_core::*;

/// Deterministic 32-bit hash-based uniform generator in `[0, 1)` that matches `benchmarks/reference.c`
/// and `benchmarks/check.py` bit-for-bit across Rust, C, and Python/NumPy.
#[inline]
fn det_u01(idx: u64) -> f64 {
    let x = idx.wrapping_mul(1_664_525_u64).wrapping_add(1_013_904_223_u64) & 0xFFFF_FFFF_u64;
    let y = x.wrapping_mul(2_269_547_7_u64).wrapping_add(1_u64) & 0xFFFF_FFFF_u64;
    (y as f64) / 4_294_967_296.0
}

fn build_benchmark_tape() -> Vec<MarketBar> {
    let m = 390usize;
    let mut bars = Vec::with_capacity(m);
    let mut mid = 150.0_f64;
    for i in 0..m {
        let u = det_u01(10_000 + i as u64) - 0.5;
        let drift = 0.00005 + 0.0014 * u;
        mid *= (drift).exp();
        let frac = (i as f64) / ((m - 1) as f64);
        // Intraday U-shaped volume profile
        let u_shape = 1.0 + 1.8 * (2.0 * frac - 1.0).powi(2);
        let vol = 18_000.0 * u_shape * (0.85 + 0.30 * det_u01(20_000 + i as u64));
        let price = mid * (1.0 + 0.0002 * (det_u01(30_000 + i as u64) - 0.5));
        bars.push(MarketBar {
            timestamp_s: (i as f64) * 60.0,
            price,
            volume: vol,
            mid,
        });
    }
    bars
}

fn workload_perold_blotter_tca() -> f64 {
    let bars = build_benchmark_tape();
    let n_orders = 2_000usize;
    let k_fills = 25usize;
    let venues = ["XNAS", "XNYS", "IEXG", "DARK"];
    let close_price = bars.last().unwrap().price;

    let mut is_reports = Vec::with_capacity(n_orders);
    let mut tagged_fills = Vec::with_capacity(n_orders * k_fills);
    let mut sum_arr_slip = 0.0;
    let mut sum_pwp_slip = 0.0;
    let mut sum_ivwap_slip = 0.0;
    let mut sum_twap_slip = 0.0;

    for o in 0..n_orders {
        let base = 100_000 + (o as u64) * 64;
        let side = if (o & 1) == 0 { Side::Buy } else { Side::Sell };
        let s = side.sign();
        let arr_bar = 5 + (o % 220);
        let dur_bars = 20 + (o % 100);
        let end_bar = (arr_bar + dur_bars).min(385);
        let dec_bar = arr_bar.saturating_sub(2);

        let target_qty = 10_000.0 + 40_000.0 * det_u01(base);
        let fill_frac = 0.80 + 0.20 * det_u01(base + 1);
        let total_fill_qty = target_qty * fill_frac;

        let order = ParentOrder {
            order_id: format!("O{o}"),
            side,
            target_qty,
            decision_price: bars[dec_bar].mid,
            arrival_price: bars[arr_bar].mid,
            close_price,
            decision_time_s: bars[dec_bar].timestamp_s,
            arrival_time_s: bars[arr_bar].timestamp_s,
            end_time_s: bars[end_bar].timestamp_s,
            adv: 2_500_000.0,
            daily_volatility: 0.018,
        };

        let mut fills = Vec::with_capacity(k_fills);
        let qty_each = total_fill_qty / (k_fills as f64);
        for k in 0..k_fills {
            let f_bar = arr_bar + ((end_bar - arr_bar) * k) / (k_fills - 1).max(1);
            let m_fill = bars[f_bar].mid;
            let spread = 0.04;
            let v_idx = (o + k) & 3;
            let half_sp_mult = match v_idx {
                0 => 0.55,
                1 => 0.45,
                2 => 0.25,
                _ => 0.15,
            };
            let exec_p = m_fill + s * half_sp_mult * spread;
            let fee = match v_idx {
                0 => 0.0028 * qty_each,
                1 => -0.0012 * qty_each,
                2 => 0.0009 * qty_each,
                _ => 0.0004 * qty_each,
            };
            let cf = ChildFill {
                timestamp_s: bars[f_bar].timestamp_s,
                qty: qty_each,
                price: exec_p,
                venue: venues[v_idx].to_string(),
                commission: 0.003 * qty_each,
                fee,
                mid_at_fill: m_fill,
                spread_at_fill: spread,
            };
            tagged_fills.push((side, cf.clone()));
            fills.push(cf);
        }

        let is = compute_implementation_shortfall(&order, &fills).unwrap();
        let bm = compute_benchmark_slippage(&order, &fills, &bars, 0.20).unwrap();
        sum_arr_slip += bm.arrival_slippage_bps;
        sum_pwp_slip += bm.pwp_slippage_bps;
        sum_ivwap_slip += bm.interval_vwap_slippage_bps;
        sum_twap_slip += bm.twap_slippage_bps;
        is_reports.push(is);
    }

    let summary = aggregate_portfolio_shortfall(&is_reports).unwrap();
    let venues_tox = compute_venue_toxicity(&tagged_fills, &bars, 60.0, 300.0).unwrap();
    let tox_sum: f64 = venues_tox
        .iter()
        .map(|v| v.toxicity_score + v.all_in_cost_bps)
        .sum();

    let n_f = n_orders as f64;
    summary.total_shortfall_bps
        + summary.delay_bps
        + summary.execution_bps
        + summary.opportunity_bps
        + (sum_arr_slip + sum_pwp_slip + sum_ivwap_slip + sum_twap_slip) / n_f
        + tox_sum
}

fn workload_almgren_chriss_frontier() -> f64 {
    let params = AlmgrenChrissParams {
        shares: 500_000.0,
        horizon: 1.0,
        steps: 390,
        sigma: 2.40,
        gamma: 1.5e-7,
        eta: 1.8e-6,
        epsilon: 0.02,
    };

    let n_lam = 2_000usize;
    let log_min = (1e-9_f64).ln();
    let log_max = (1e-2_f64).ln();
    let mut acc = 0.0_f64;

    for i in 0..n_lam {
        let lam = if i == 0 {
            0.0
        } else {
            let frac = ((i - 1) as f64) / ((n_lam - 2) as f64);
            (log_min + frac * (log_max - log_min)).exp()
        };
        let traj = solve_almgren_chriss(&params, lam).unwrap();
        acc += (traj.expected_cost + 1e-3 * traj.std_dev) * 1e-6;
    }

    // Time-varying U-shaped volume & volatility intraday Thomas tridiagonal solves
    let n_steps = 390usize;
    let tau = 1.0 / (n_steps as f64);
    let taus = vec![tau; n_steps];
    let mut base_sigmas = Vec::with_capacity(n_steps);
    let mut base_etas = Vec::with_capacity(n_steps);
    for k in 0..n_steps {
        let f = (k as f64) / ((n_steps - 1) as f64);
        let u_vol = 1.0 + 1.5 * (2.0 * f - 1.0).powi(2);
        let vol_mult = 1.0 + 0.6 * (2.0 * f - 1.0).powi(2);
        base_sigmas.push(2.40 * vol_mult);
        base_etas.push(1.8e-6 / u_vol);
    }
    let profile = TimeVaryingProfile {
        shares: 500_000.0,
        taus,
        sigmas: base_sigmas,
        etas: base_etas,
        gamma: 1.5e-7,
        epsilon: 0.02,
    };
    let n_tv = 500usize;
    for i in 0..n_tv {
        let frac = (i as f64) / ((n_tv - 1) as f64);
        let lam = (log_min + frac * (log_max - log_min)).exp();
        let traj = solve_time_varying_almgren_chriss(&profile, lam).unwrap();
        acc += (traj.expected_cost + 1e-3 * traj.std_dev) * 1e-6;
    }

    acc
}

fn workload_impact_gatheral_kissell() -> f64 {
    // Part A: 120 Gatheral (2010) power-law transient decay schedules over N = 120 intervals
    let n_sched = 120usize;
    let n_steps = 120usize;
    let offsets = [0.0, 15.0, 60.0, 180.0, 600.0];
    let taus = vec![30.0_f64; n_steps];
    let mut acc = 0.0_f64;

    for s_idx in 0..n_sched {
        let gamma_decay = 0.52 + 0.004 * (s_idx as f64);
        let model = GatheralModel {
            kappa: 0.0045,
            delta: 0.50,
            permanent_weight: 0.30,
            kernel: DecayKernel::PowerLaw {
                tau_0: 30.0,
                gamma: gamma_decay,
            },
        };
        let decay_rate = 0.01 + 0.0005 * (s_idx as f64);
        let mut trades = Vec::with_capacity(n_steps);
        let mut w_sum = 0.0;
        for k in 0..n_steps {
            let w = (-decay_rate * (k as f64)).exp();
            trades.push(w);
            w_sum += w;
        }
        for t in &mut trades {
            *t = (*t / w_sum) * 100_000.0;
        }
        let sim = simulate_gatheral_schedule(&model, &trades, &taus).unwrap();
        let rev = gatheral_post_trade_reversion(&model, &trades, &taus, &offsets).unwrap();
        let rev_sum: f64 = rev.iter().sum();
        acc += sim.total_execution_cost * 1e-5 + sim.terminal_impact + rev_sum;
    }

    // Part B: 100 Kissell-Glantz I-Star Levenberg-Marquardt calibrations on 300 observations each
    let n_cal = 100usize;
    let n_obs = 300usize;
    let mut obs = Vec::with_capacity(n_obs);
    for c in 0..n_cal {
        obs.clear();
        let true_p = KissellIStarParams {
            a1: 6500.0 + 20.0 * (c as f64),
            a2: 0.52 + 0.001 * ((c % 15) as f64),
            a3: 0.94 + 0.005 * ((c % 10) as f64),
            b1: 0.84 + 0.005 * ((c % 12) as f64),
            a4: 0.45 + 0.01 * ((c % 10) as f64),
        };
        for i in 0..n_obs {
            let seed = 500_000 + (c as u64) * 1024 + (i as u64) * 3;
            let size_adv = 0.005 + 0.145 * det_u01(seed);
            let vol = 0.010 + 0.030 * det_u01(seed + 1);
            let pov = 0.03 + 0.32 * det_u01(seed + 2);
            let true_bps = kissell_istar_impact(&true_p, size_adv, vol, pov).unwrap().total_bps;
            let noise = 0.25 * (det_u01(seed + 777) - 0.5);
            obs.push(ImpactObservation {
                size_adv,
                volatility: vol,
                pov,
                observed_impact_bps: (true_bps + noise).max(0.05),
            });
        }
        let fit = calibrate_kissell_istar(&obs, KissellIStarParams::default(), 40, 1e-10).unwrap();
        acc += fit.params.a1 * 1e-3
            + fit.params.a2
            + fit.params.a3
            + fit.params.b1
            + fit.params.a4
            + fit.rmse_bps;
    }

    acc
}

fn median_ms(mut vals: Vec<f64>) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn run_bench(iterations: usize) {
    // Warmup each kernel once
    let _ = workload_perold_blotter_tca();
    let _ = workload_almgren_chriss_frontier();
    let _ = workload_impact_gatheral_kissell();

    let mut t_perold = Vec::with_capacity(iterations);
    let mut chk_perold = 0.0;
    for _ in 0..iterations {
        let t0 = Instant::now();
        chk_perold = workload_perold_blotter_tca();
        t_perold.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let mut t_ac = Vec::with_capacity(iterations);
    let mut chk_ac = 0.0;
    for _ in 0..iterations {
        let t0 = Instant::now();
        chk_ac = workload_almgren_chriss_frontier();
        t_ac.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let mut t_imp = Vec::with_capacity(iterations);
    let mut chk_imp = 0.0;
    for _ in 0..iterations {
        let t0 = Instant::now();
        chk_imp = workload_impact_gatheral_kissell();
        t_imp.push(t0.elapsed().as_secs_f64() * 1000.0);
    }

    let fmt_vec = |v: &[f64]| -> String {
        let inner: Vec<String> = v.iter().map(|x| format!("{x:.4}")).collect();
        format!("[{}]", inner.join(", "))
    };

    println!("{{");
    println!("  \"iterations\": {iterations},");
    println!("  \"workloads\": {{");
    println!(
        "    \"perold_blotter_tca\": {{\"median_ms\": {:.4}, \"runs_ms\": {}, \"checksum\": {:.12e}}},",
        median_ms(t_perold.clone()),
        fmt_vec(&t_perold),
        chk_perold
    );
    println!(
        "    \"almgren_chriss_frontier\": {{\"median_ms\": {:.4}, \"runs_ms\": {}, \"checksum\": {:.12e}}},",
        median_ms(t_ac.clone()),
        fmt_vec(&t_ac),
        chk_ac
    );
    println!(
        "    \"impact_gatheral_kissell\": {{\"median_ms\": {:.4}, \"runs_ms\": {}, \"checksum\": {:.12e}}}",
        median_ms(t_imp.clone()),
        fmt_vec(&t_imp),
        chk_imp
    );
    println!("  }}");
    println!("}}");
}

fn cmd_ac(args: &[String]) {
    let mut shares = 1_000_000.0_f64;
    let mut horizon = 5.0_f64;
    let mut steps = 10usize;
    let mut sigma = 0.95_f64;
    let mut gamma = 2.5e-7_f64;
    let mut eta = 2.5e-6_f64;
    let mut epsilon = 0.0625_f64;
    let mut lambda = 1e-6_f64;

    let mut i = 0;
    while i + 1 < args.len() {
        match args[i].as_str() {
            "--shares" => shares = args[i + 1].parse().unwrap_or(shares),
            "--horizon" => horizon = args[i + 1].parse().unwrap_or(horizon),
            "--steps" => steps = args[i + 1].parse().unwrap_or(steps),
            "--sigma" => sigma = args[i + 1].parse().unwrap_or(sigma),
            "--gamma" => gamma = args[i + 1].parse().unwrap_or(gamma),
            "--eta" => eta = args[i + 1].parse().unwrap_or(eta),
            "--epsilon" => epsilon = args[i + 1].parse().unwrap_or(epsilon),
            "--lambda" => lambda = args[i + 1].parse().unwrap_or(lambda),
            _ => {}
        }
        i += 2;
    }

    let params = AlmgrenChrissParams {
        shares,
        horizon,
        steps,
        sigma,
        gamma,
        eta,
        epsilon,
    };
    let traj = solve_almgren_chriss(&params, lambda).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        process::exit(1);
    });
    println!("Almgren-Chriss Optimal Liquidation Trajectory");
    println!(
        "X={:.0} T={:.2} N={} lambda={:.3e} kappa={:.6} half_life={:.4}",
        shares, horizon, steps, traj.lambda, traj.kappa, traj.half_life
    );
    println!(
        "E[IS]={:.2} (perm={:.2}, fixed={:.2}, temp={:.2})  Std[IS]={:.2}  U={:.2}",
        traj.expected_cost,
        traj.permanent_cost,
        traj.fixed_cost,
        traj.temporary_cost,
        traj.std_dev,
        traj.utility
    );
    println!("step  time      holdings       trade      frac");
    for k in 0..traj.trades.len() {
        println!(
            "{:>4}  {:>8.4}  {:>12.2}  {:>10.2}  {:>7.2}%",
            k + 1,
            traj.times[k + 1],
            traj.holdings[k + 1],
            traj.trades[k],
            100.0 * traj.trades[k] / shares
        );
    }
}

fn cmd_demo() {
    let bars = build_benchmark_tape();
    let order = ParentOrder {
        order_id: "INST-2026-001".into(),
        side: Side::Buy,
        target_qty: 50_000.0,
        decision_price: bars[10].mid,
        arrival_price: bars[15].mid,
        close_price: bars.last().unwrap().price,
        decision_time_s: bars[10].timestamp_s,
        arrival_time_s: bars[15].timestamp_s,
        end_time_s: bars[135].timestamp_s,
        adv: 2_500_000.0,
        daily_volatility: 0.018,
    };
    let venues = ["XNAS", "XNYS", "IEXG", "DARK"];
    let mut fills = Vec::new();
    for k in 0..20 {
        let b_idx = 15 + k * 6;
        let m = bars[b_idx].mid;
        let v = venues[k % 4];
        let spread = 0.04;
        fills.push(ChildFill {
            timestamp_s: bars[b_idx].timestamp_s,
            qty: 2_250.0, // 45,000 / 50,000 = 90% fill rate
            price: m + 0.012,
            venue: v.into(),
            commission: 6.75,
            fee: if v == "XNYS" { -2.70 } else { 4.50 },
            mid_at_fill: m,
            spread_at_fill: spread,
        });
    }

    let is = compute_implementation_shortfall(&order, &fills).unwrap();
    let bm = compute_benchmark_slippage(&order, &fills, &bars, 0.20).unwrap();
    let rev = compute_post_trade_reversion(&order, &fills, &bars, &[60.0, 300.0, 900.0]).unwrap();
    let tagged: Vec<(Side, ChildFill)> = fills.iter().cloned().map(|f| (order.side, f)).collect();
    let tox = compute_venue_toxicity(&tagged, &bars, 60.0, 300.0).unwrap();

    println!("=== Perold (1988) Implementation Shortfall ({}) ===", is.order_id);
    println!(
        "Fill Rate: {:.1}% | VWAP Exec: {:.4} | Total IS: {:.2} bps (${:.2}) | Residual: {:.2e}",
        100.0 * is.fill_rate,
        is.vwap_exec.unwrap(),
        is.total_shortfall_bps,
        is.total_shortfall,
        is.conservation_residual
    );
    println!(
        "  Delay: {:.2} bps | Execution: {:.2} bps (Spread: {:.2}, Drift: {:.2}) | Opportunity: {:.2} bps | Explicit: {:.2} bps",
        is.delay_bps,
        is.execution_bps,
        is.spread_bps,
        is.market_impact_drift_bps,
        is.opportunity_bps,
        is.explicit_bps
    );
    println!("=== Benchmark Slippage (bps) ===");
    println!(
        "  Arrival: {:.2} | Full-Day VWAP: {:.2} | IVWAP: {:.2} | TWAP: {:.2} | PWP20: {:.2} | MOC: {:.2}",
        bm.arrival_slippage_bps,
        bm.full_day_vwap_slippage_bps,
        bm.interval_vwap_slippage_bps,
        bm.twap_slippage_bps,
        bm.pwp_slippage_bps,
        bm.moc_slippage_bps
    );
    println!("=== Post-Trade Markouts & Reversion ===");
    for h in &rev.horizons {
        println!(
            "  +{:>4.0}s: Markout={:>6.2} bps | RealizedSpread={:>6.2} bps | Reversion={:>6.2} bps | 605_Res={:.1e}",
            h.horizon_s, h.markout_bps, h.realized_spread_bps, h.post_trade_reversion_bps, h.spread_identity_residual
        );
    }
    println!("=== Venue Toxicity ===");
    for v in &tox {
        println!(
            "  {:4} fills={:>2} share={:>5.1}% eff_sp={:>5.2}bps mo60={:>6.2}bps all_in={:>5.2}bps tox={:>6.2}",
            v.venue,
            v.fill_count,
            100.0 * v.volume_share,
            v.effective_spread_bps,
            v.short_markout_bps,
            v.all_in_cost_bps,
            v.toxicity_score
        );
    }
}

fn print_usage() {
    eprintln!("tca - Institutional Transaction Cost Analysis & Optimal Execution CLI");
    eprintln!("Usage:");
    eprintln!("  tca demo");
    eprintln!("  tca ac [--shares X --horizon T --steps N --sigma S --gamma G --eta E --epsilon C --lambda L]");
    eprintln!("  tca bench [--iterations N]");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(0);
    }
    match args[1].as_str() {
        "demo" => cmd_demo(),
        "ac" => cmd_ac(&args[2..]),
        "bench" => {
            let mut iters = 9usize;
            if args.len() >= 4 && args[2] == "--iterations" {
                iters = args[3].parse().unwrap_or(9);
            }
            run_bench(iters);
        }
        "-h" | "--help" | "help" => print_usage(),
        other => {
            eprintln!("unknown subcommand: {other}");
            print_usage();
            process::exit(2);
        }
    }
}
