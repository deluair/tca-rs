use tca_core::*;

fn assert_close(a: f64, b: f64, rel_tol: f64, abs_tol: f64, label: &str) {
    let diff = (a - b).abs();
    let bound = abs_tol.max(rel_tol * a.abs().max(b.abs()));
    assert!(
        diff <= bound,
        "{label}: expected {b:.12e}, got {a:.12e} (diff={diff:.3e}, bound={bound:.3e})"
    );
}

#[test]
fn test_perold_is_exact_conservation_buy_and_sell() {
    // Classic Perold (1988) buy order with partial fill (80% filled)
    let buy_order = ParentOrder {
        order_id: "ORD-BUY-1".into(),
        side: Side::Buy,
        target_qty: 10_000.0,
        decision_price: 100.00,
        arrival_price: 100.40,
        close_price: 102.00,
        decision_time_s: 0.0,
        arrival_time_s: 120.0,
        end_time_s: 3600.0,
        adv: 500_000.0,
        daily_volatility: 0.02,
    };
    let buy_fills = vec![
        ChildFill {
            timestamp_s: 300.0,
            qty: 3_000.0,
            price: 100.60,
            venue: "XNAS".into(),
            commission: 15.0,
            fee: 9.0,
            mid_at_fill: 100.55,
            spread_at_fill: 0.10,
        },
        ChildFill {
            timestamp_s: 1800.0,
            qty: 5_000.0,
            price: 101.20,
            venue: "XNYS".into(),
            commission: 25.0,
            fee: -5.0, // maker rebate
            mid_at_fill: 101.18,
            spread_at_fill: 0.08,
        },
    ];

    let is = compute_implementation_shortfall(&buy_order, &buy_fills).unwrap();
    // Paper P&L = 10_000 * (102 - 100) = 20_000
    assert_close(is.paper_pnl, 20_000.0, 1e-12, 1e-9, "buy paper_pnl");
    // Exec notional = 3000*100.60 + 5000*101.20 = 301_800 + 506_000 = 807_800; VWAP = 100.975
    assert_close(is.vwap_exec.unwrap(), 100.975, 1e-12, 1e-9, "buy vwap_exec");
    // Explicit = 15 + 9 + 25 - 5 = 44
    assert_close(is.explicit_cost, 44.0, 1e-12, 1e-9, "buy explicit");
    // Actual P&L = 8000 * (102 - 100.975) - 44 = 8200 - 44 = 8156
    assert_close(is.actual_pnl, 8156.0, 1e-12, 1e-9, "buy actual_pnl");
    // Total IS = 20_000 - 8156 = 11_844
    assert_close(is.total_shortfall, 11_844.0, 1e-12, 1e-9, "buy total_shortfall");
    // Delay = 8000 * (100.40 - 100.00) = 3200
    assert_close(is.delay_cost, 3200.0, 1e-12, 1e-9, "buy delay");
    // Execution = 8000 * (100.975 - 100.40) = 4600
    assert_close(is.execution_cost, 4600.0, 1e-12, 1e-9, "buy execution");
    // Opportunity = 2000 * (102.00 - 100.00) = 4000
    assert_close(is.opportunity_cost, 4000.0, 1e-12, 1e-9, "buy opportunity");
    // Exact 4-way conservation
    assert!(is.conservation_residual < 1e-9);
    // Exact execution sub-decomposition: spread + impact_drift == execution_cost
    assert_close(
        is.spread_cost + is.market_impact_drift,
        is.execution_cost,
        1e-12,
        1e-9,
        "spread + drift == execution",
    );
    // Exact alternative delay+opportunity identity
    assert_close(
        is.full_order_delay_cost + is.arrival_opportunity_cost,
        is.delay_cost + is.opportunity_cost,
        1e-12,
        1e-9,
        "full delay + arrival opp == delay + opp",
    );
    // Basis points sum identity
    assert_close(
        is.delay_bps + is.execution_bps + is.opportunity_bps + is.explicit_bps,
        is.total_shortfall_bps,
        1e-12,
        1e-9,
        "bps sum == total_bps",
    );

    // Exact sign symmetry for a mirrored Sell order
    let sell_order = ParentOrder {
        order_id: "ORD-SELL-1".into(),
        side: Side::Sell,
        target_qty: 10_000.0,
        decision_price: 100.00,
        arrival_price: 99.60,
        close_price: 98.00,
        decision_time_s: 0.0,
        arrival_time_s: 120.0,
        end_time_s: 3600.0,
        adv: 500_000.0,
        daily_volatility: 0.02,
    };
    let sell_fills = vec![
        ChildFill {
            timestamp_s: 300.0,
            qty: 3_000.0,
            price: 99.40,
            venue: "XNAS".into(),
            commission: 15.0,
            fee: 9.0,
            mid_at_fill: 99.45,
            spread_at_fill: 0.10,
        },
        ChildFill {
            timestamp_s: 1800.0,
            qty: 5_000.0,
            price: 98.80,
            venue: "XNYS".into(),
            commission: 25.0,
            fee: -5.0,
            mid_at_fill: 98.82,
            spread_at_fill: 0.08,
        },
    ];
    let is_sell = compute_implementation_shortfall(&sell_order, &sell_fills).unwrap();
    assert_close(is_sell.total_shortfall, is.total_shortfall, 1e-12, 1e-9, "mirrored sell total IS");
    assert_close(is_sell.delay_cost, is.delay_cost, 1e-12, 1e-9, "mirrored sell delay");
    assert_close(is_sell.execution_cost, is.execution_cost, 1e-12, 1e-9, "mirrored sell execution");
    assert_close(is_sell.opportunity_cost, is.opportunity_cost, 1e-12, 1e-9, "mirrored sell opp");
    assert!(is_sell.conservation_residual < 1e-9);

    // Zero-fill order: 100% opportunity cost
    let zero_is = compute_implementation_shortfall(&buy_order, &[]).unwrap();
    assert_eq!(zero_is.filled_qty, 0.0);
    assert_eq!(zero_is.vwap_exec, None);
    assert_close(zero_is.opportunity_cost, 20_000.0, 1e-12, 1e-9, "zero fill opp");
    assert_close(zero_is.total_shortfall, 20_000.0, 1e-12, 1e-9, "zero fill total");

    // Portfolio aggregation conservation
    let summary = aggregate_portfolio_shortfall(&[is, is_sell]).unwrap();
    assert_eq!(summary.order_count, 2);
    assert_close(
        summary.delay_bps + summary.execution_bps + summary.opportunity_bps + summary.explicit_bps,
        summary.total_shortfall_bps,
        1e-12,
        1e-9,
        "portfolio bps identity",
    );
}

#[test]
fn test_almgren_chriss_exact_identities_and_thomas_parity() {
    // Classic Almgren & Chriss (2001) Table 1 benchmark parameter scale
    let params = AlmgrenChrissParams {
        shares: 1_000_000.0,
        horizon: 5.0,
        steps: 5,
        sigma: 0.95, // 50 * 0.019 approx
        gamma: 2.5e-7,
        eta: 2.5e-6,
        epsilon: 0.0625,
    };

    // 1. TWAP limit (lambda = 0)
    let twap = solve_almgren_chriss(&params, 0.0).unwrap();
    assert_eq!(twap.trades.len(), 5);
    for &nk in &twap.trades {
        assert_close(nk, 200_000.0, 1e-12, 1e-9, "TWAP equal trades");
    }
    assert_close(twap.holdings[0], 1_000_000.0, 1e-12, 1e-9, "x_0 == X");
    assert_close(twap.holdings[5], 0.0, 1e-12, 1e-9, "x_N == 0");

    // 2. Discrete trajectory sum == exact closed-form Eq. 18-19 across 12 orders of magnitude of lambda
    for &lam in &[1e-12, 1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-2, 1.0, 1e4, 1e10] {
        let traj = solve_almgren_chriss(&params, lam).unwrap();
        let (e_cf, v_cf) = closed_form_ev(&params, lam).unwrap();
        assert_close(traj.expected_cost, e_cf, 1e-10, 1e-6, &format!("E closed-form lam={lam}"));
        assert_close(traj.variance, v_cf, 1e-10, 1e-6, &format!("V closed-form lam={lam}"));

        // Sum of trades == X and n_k == x_{k-1} - x_k
        let trade_sum: f64 = traj.trades.iter().sum();
        assert_close(trade_sum, params.shares, 1e-12, 1e-6, "sum(n_k) == X");
        for k in 0..params.steps {
            assert_close(
                traj.trades[k],
                traj.holdings[k] - traj.holdings[k + 1],
                1e-11,
                1e-6,
                "n_k == x_{k-1} - x_k",
            );
            assert!(traj.trades[k] >= -1e-9, "non-negative trades");
        }
    }

    // 3. Parity between uniform closed-form Almgren-Chriss and O(N) Thomas tridiagonal solver
    let profile = TimeVaryingProfile {
        shares: params.shares,
        taus: vec![params.tau(); params.steps],
        sigmas: vec![params.sigma; params.steps],
        etas: vec![params.eta; params.steps],
        gamma: params.gamma,
        epsilon: params.epsilon,
    };
    for &lam in &[0.0, 1e-7, 2e-6, 5e-5, 1e-2] {
        let exact = solve_almgren_chriss(&params, lam).unwrap();
        let tv = solve_time_varying_almgren_chriss(&profile, lam).unwrap();
        assert_close(tv.expected_cost, exact.expected_cost, 1e-11, 1e-6, "Thomas vs exact E");
        assert_close(tv.variance, exact.variance, 1e-11, 1e-6, "Thomas vs exact V");
        for j in 0..=params.steps {
            assert_close(tv.holdings[j], exact.holdings[j], 1e-11, 1e-6, "Thomas vs exact x_j");
        }
    }

    // 4. Discrete N=2000 converges to continuous-time Almgren-Chriss limit
    let fine = AlmgrenChrissParams {
        steps: 2000,
        ..params
    };
    let d_sol = solve_almgren_chriss(&fine, 2e-6).unwrap();
    let c_sol = solve_continuous_almgren_chriss(
        params.shares,
        params.horizon,
        params.sigma,
        params.gamma,
        params.eta,
        params.epsilon,
        2e-6,
    )
    .unwrap();
    assert_close(d_sol.expected_cost, c_sol.expected_cost, 1e-3, 1.0, "discrete->continuous E");
    // Euler-Maclaurin boundary correction: right-endpoint sum tau*sum_{j=1}^{N-1} x_j^2
    // differs from integral_0^T x(t)^2 dt by 0.5 * sigma^2 * X^2 * tau + O(tau^2).
    let em_corr = 0.5 * params.sigma * params.sigma * params.shares * params.shares * fine.tau();
    assert_close(d_sol.variance + em_corr, c_sol.variance, 1e-4, 1.0, "discrete+EM -> continuous V");

    // 5. Monotonicity of efficient frontier: as lambda increases, E increases and V decreases
    let frontier = efficient_frontier_logspace(&params, 1e-9, 1e-2, 40).unwrap();
    for i in 1..frontier.len() {
        assert!(
            frontier[i].expected_cost >= frontier[i - 1].expected_cost - 1e-6,
            "frontier E must be non-decreasing"
        );
        assert!(
            frontier[i].variance <= frontier[i - 1].variance + 1e-6,
            "frontier V must be non-increasing"
        );
    }

    // 6. Target-variance root finder recovers exact variance
    let target_v = 0.35 * twap.variance;
    let solved = solve_lambda_for_target_variance(&params, target_v).unwrap();
    assert_close(solved.variance, target_v, 1e-9, 1e-3, "target variance solver");

    // 7. Extreme kappa*T overflow safety (kappa*T > 1000 must not produce NaN/Inf)
    let extreme = solve_almgren_chriss(&fine, 1e8).unwrap();
    assert!(extreme.expected_cost.is_finite());
    assert!(extreme.variance.is_finite());
    assert_close(extreme.trades.iter().sum(), params.shares, 1e-11, 1e-6, "extreme sum(n_k)");
}

#[test]
fn test_gatheral_impact_integrals_nda_and_reversion_separation() {
    // 1. Permanent-only linear limit: path-independent cost == 0.5 * gamma * X^2
    let gamma = 2.0e-5;
    let perm_model = GatheralModel {
        kappa: gamma,
        delta: 1.0,
        permanent_weight: 1.0,
        kernel: DecayKernel::PowerLaw {
            tau_0: 10.0,
            gamma: 0.5,
        },
    };
    let trades_front = [600.0, 250.0, 100.0, 50.0];
    let trades_back = [50.0, 100.0, 250.0, 600.0];
    let taus = [15.0, 25.0, 20.0, 40.0];
    let sim1 = simulate_gatheral_schedule(&perm_model, &trades_front, &taus).unwrap();
    let sim2 = simulate_gatheral_schedule(&perm_model, &trades_back, &taus).unwrap();
    let exact_perm = 0.5 * gamma * 1000.0_f64.powi(2);
    assert_close(sim1.total_execution_cost, exact_perm, 1e-12, 1e-12, "perm front cost");
    assert_close(sim2.total_execution_cost, exact_perm, 1e-12, 1e-12, "perm back cost");
    assert!(sim1.no_dynamic_arbitrage);

    // 2. Verify Gatheral analytical double integral against fine numerical midpoint quadrature
    for kernel in [
        DecayKernel::PowerLaw { tau_0: 20.0, gamma: 0.55 },
        DecayKernel::PowerLaw { tau_0: 20.0, gamma: 1.0 },
        DecayKernel::PowerLaw { tau_0: 20.0, gamma: 2.0 },
        DecayKernel::Exponential { rho: 0.04 },
    ] {
        let model = GatheralModel {
            kappa: 0.015,
            delta: 0.5,
            permanent_weight: 0.25,
            kernel,
        };
        let sim = simulate_gatheral_schedule(&model, &[400.0, 300.0, 200.0], &[10.0, 15.0, 20.0]).unwrap();
        // Fine numerical quadrature on 1800 substeps (dt = 45 / 1800 = 0.025)
        let n_sub = 1800usize;
        let t_tot = 45.0;
        let h = t_tot / (n_sub as f64);
        let rate_at = |t: f64| -> f64 {
            if t < 10.0 {
                40.0
            } else if t < 25.0 {
                20.0
            } else {
                10.0
            }
        };
        let mut quad_cost = 0.0;
        for i in 0..n_sub {
            let ti = (i as f64 + 0.5) * h;
            let vi = rate_at(ti);
            let mut ds = 0.0;
            for j in 0..i {
                let tj = (j as f64 + 0.5) * h;
                ds += model.instantaneous_impact(rate_at(tj)) * model.propagator(ti - tj) * h;
            }
            // Half-cell self contribution
            ds += model.instantaneous_impact(vi) * model.propagator(0.25 * h) * (0.5 * h);
            quad_cost += vi * ds * h;
        }
        assert_close(
            sim.total_execution_cost,
            quad_cost,
            2e-3,
            1e-4,
            "Gatheral analytical vs quadrature",
        );
    }

    // 3. NDA check: power-law delta=0.5 requires gamma >= 0.5; exponential requires delta == 1
    let nda_ok = GatheralModel {
        kappa: 1.0,
        delta: 0.5,
        permanent_weight: 0.3,
        kernel: DecayKernel::PowerLaw { tau_0: 30.0, gamma: 0.5 },
    };
    let nda_bad = GatheralModel {
        kappa: 1.0,
        delta: 0.5,
        permanent_weight: 0.3,
        kernel: DecayKernel::PowerLaw { tau_0: 30.0, gamma: 0.3 },
    };
    assert!(nda_ok.satisfies_no_dynamic_arbitrage());
    assert!(!nda_bad.satisfies_no_dynamic_arbitrage());

    // 4. Post-trade reversion decays monotonically toward permanent level
    let offsets = [0.0, 10.0, 30.0, 100.0, 500.0, 5000.0];
    let rev = gatheral_post_trade_reversion(&nda_ok, &[500.0, 500.0], &[30.0, 30.0], &offsets).unwrap();
    for i in 1..rev.len() {
        assert!(rev[i] < rev[i - 1], "post-trade impact must decay monotonically");
    }

    // 5. Levenberg-Marquardt separation of temp vs perm impact from exact synthetic curve
    let true_p = ReversionDecayParams {
        permanent_bps: 12.5,
        temporary_bps: 28.0,
        tau_0: 45.0,
        gamma: 0.65,
    };
    let ts: Vec<f64> = (0..25).map(|i| (i as f64) * 30.0).collect();
    let ys: Vec<f64> = ts
        .iter()
        .map(|&t| true_p.permanent_bps + true_p.temporary_bps * (1.0 + t / true_p.tau_0).powf(-true_p.gamma))
        .collect();
    let fit = separate_temp_perm_impact(&ts, &ys, 100, 1e-12).unwrap();
    assert!(fit.r_squared > 0.999999);
    assert_close(fit.params.permanent_bps, true_p.permanent_bps, 1e-4, 1e-3, "recovered perm");
    assert_close(fit.params.temporary_bps, true_p.temporary_bps, 1e-4, 1e-3, "recovered temp");
    assert_close(fit.params.tau_0, true_p.tau_0, 1e-3, 1e-2, "recovered tau_0");
    assert_close(fit.params.gamma, true_p.gamma, 1e-3, 1e-3, "recovered gamma");
}

#[test]
fn test_kissell_istar_lm_calibration_recovery() {
    let true_params = KissellIStarParams {
        a1: 6800.0,
        a2: 0.58,
        a3: 0.95,
        b1: 0.86,
        a4: 0.48,
    };
    let mut obs = Vec::new();
    for i in 0..80 {
        let size_adv = 0.005 + 0.0025 * ((i % 20) as f64);
        let vol = 0.012 + 0.004 * (((i / 20) % 4) as f64);
        let pov = 0.04 + 0.03 * (((i * 7) % 10) as f64);
        let bd = kissell_istar_impact(&true_params, size_adv, vol, pov).unwrap();
        obs.push(ImpactObservation {
            size_adv,
            volatility: vol,
            pov,
            observed_impact_bps: bd.total_bps,
        });
    }

    let initial = KissellIStarParams::default();
    let cal = calibrate_kissell_istar(&obs, initial, 100, 1e-11).unwrap();
    assert!(cal.converged, "LM must converge on noiseless Kissell I-Star");
    assert!(cal.rmse_bps < 1e-7, "RMSE should be near zero, got {}", cal.rmse_bps);
    assert_close(cal.params.a1, true_params.a1, 1e-6, 1e-4, "a1");
    assert_close(cal.params.a2, true_params.a2, 1e-6, 1e-6, "a2");
    assert_close(cal.params.a3, true_params.a3, 1e-6, 1e-6, "a3");
    assert_close(cal.params.b1, true_params.b1, 1e-6, 1e-6, "b1");
    assert_close(cal.params.a4, true_params.a4, 1e-6, 1e-6, "a4");
}

#[test]
fn test_benchmarks_pwp_sec605_identity_and_venue_toxicity() {
    // 10 uniform 60-second market bars
    let bars: Vec<MarketBar> = (0..10)
        .map(|i| MarketBar {
            timestamp_s: (i as f64) * 60.0,
            price: 100.0 + 0.10 * (i as f64),
            volume: 10_000.0,
            mid: 100.0 + 0.10 * (i as f64),
        })
        .collect();

    // Exact PWP check: arrival at t=60, order_qty=3_000, POV=0.20 => target market vol = 15_000
    // Bar 1 (t=60, price=100.10, vol=10_000) + half of Bar 2 (t=120, price=100.20, take=5_000)
    // PWP20 = (10_000 * 100.10 + 5_000 * 100.20) / 15_000 = 100.133333...
    let pwp20 = compute_pwp(&bars, 60.0, 3_000.0, 0.20).unwrap();
    assert_close(pwp20, (10_000.0 * 100.10 + 5_000.0 * 100.20) / 15_000.0, 1e-12, 1e-12, "exact PWP20");

    let order = ParentOrder {
        order_id: "BM-1".into(),
        side: Side::Buy,
        target_qty: 3_000.0,
        decision_price: 100.00,
        arrival_price: 100.10,
        close_price: 100.90,
        decision_time_s: 0.0,
        arrival_time_s: 60.0,
        end_time_s: 240.0,
        adv: 100_000.0,
        daily_volatility: 0.015,
    };
    let fills = vec![
        ChildFill {
            timestamp_s: 60.0,
            qty: 1_500.0,
            price: 100.14,
            venue: "XNAS".into(),
            commission: 7.5,
            fee: 4.5,
            mid_at_fill: 100.10,
            spread_at_fill: 0.10,
        },
        ChildFill {
            timestamp_s: 180.0,
            qty: 1_500.0,
            price: 100.31,
            venue: "IEXG".into(),
            commission: 7.5,
            fee: 1.5,
            mid_at_fill: 100.30,
            spread_at_fill: 0.10,
        },
    ];

    let bm = compute_benchmark_slippage(&order, &fills, &bars, 0.20).unwrap();
    assert_close(bm.exec_vwap, 100.225, 1e-12, 1e-12, "exec_vwap");
    assert_close(bm.pwp_price, pwp20, 1e-12, 1e-12, "report pwp");
    assert_close(bm.moc_price, 100.90, 1e-12, 1e-12, "moc price");
    // Both fills executed inside half-spread (0.04 < 0.05 and 0.01 < 0.05) -> 100% price improvement
    assert_close(bm.price_improvement_share_rate, 1.0, 1e-12, 1e-12, "PI share rate");

    // SEC Rule 605 identity: Effective Spread == Realized Spread(dt) + 2 * Markout(dt)
    let rev = compute_post_trade_reversion(&order, &fills, &bars, &[60.0, 120.0, 300.0]).unwrap();
    for h in &rev.horizons {
        assert!(
            h.spread_identity_residual < 1e-10,
            "SEC Rule 605 ES == RS + 2*MO failed: residual={}",
            h.spread_identity_residual
        );
    }

    // Venue toxicity rollup
    let tagged: Vec<(Side, ChildFill)> = fills.into_iter().map(|f| (Side::Buy, f)).collect();
    let venues = compute_venue_toxicity(&tagged, &bars, 60.0, 180.0).unwrap();
    assert_eq!(venues.len(), 2);
    assert_eq!(venues[0].venue, "IEXG");
    assert_eq!(venues[1].venue, "XNAS");
    assert_close(venues[0].volume_share + venues[1].volume_share, 1.0, 1e-12, 1e-12, "venue share sum");
    // IEXG had tighter effective spread (0.01 vs 0.04) and lower fee -> lower all-in cost
    assert!(venues[0].all_in_cost_bps < venues[1].all_in_cost_bps);
}

#[test]
fn test_edge_cases_and_validation_guards() {
    // 1. Continuous Almgren-Chriss matches discrete N=10_000 across multiple lambda scales
    let params = AlmgrenChrissParams {
        shares: 250_000.0,
        horizon: 2.0,
        steps: 10_000,
        sigma: 1.2,
        gamma: 1.0e-7,
        eta: 3.0e-6,
        epsilon: 0.01,
    };
    for &lam in &[0.0, 1e-12, 1e-7, 1e-5, 1e-3] {
        let d = solve_almgren_chriss(&params, lam).unwrap();
        let c = solve_continuous_almgren_chriss(
            params.shares,
            params.horizon,
            params.sigma,
            params.gamma,
            params.eta,
            params.epsilon,
            lam,
        )
        .unwrap();
        assert_close(d.expected_cost, c.expected_cost, 1e-3, 1.0, &format!("cont E lam={lam}"));
        let em_corr = 0.5 * params.sigma * params.sigma * params.shares * params.shares * params.tau();
        assert_close(d.variance + em_corr, c.variance, 1e-4, 10.0, &format!("cont V+EM lam={lam}"));
    }

    // 2. Square-root law properties: scaling Q -> 4Q doubles impact for delta = 0.5
    let sq = SquareRootLawParams::default();
    let i1 = square_root_impact(&sq, 10_000.0, 1_000_000.0, 0.02).unwrap();
    let i4 = square_root_impact(&sq, 40_000.0, 1_000_000.0, 0.02).unwrap();
    assert_close(i4.total_bps, 2.0 * i1.total_bps, 1e-12, 1e-12, "sqrt law 4x size -> 2x impact");
    assert_close(i1.permanent_bps + i1.temporary_bps, i1.total_bps, 1e-12, 1e-12, "temp+perm=total");

    // 3. Invalid inputs return Err cleanly
    let bad_ac = AlmgrenChrissParams {
        shares: 100.0,
        horizon: 10.0,
        steps: 1,
        sigma: 1.0,
        gamma: 1.0, // eta_tilde = 1.0 - 0.5 * 1.0 * 10 = -4 <= 0
        eta: 1.0,
        epsilon: 0.0,
    };
    assert!(solve_almgren_chriss(&bad_ac, 1e-5).is_err());

    let bad_order = ParentOrder {
        order_id: "BAD".into(),
        side: Side::Buy,
        target_qty: 100.0,
        decision_price: 50.0,
        arrival_price: 50.0,
        close_price: 50.0,
        decision_time_s: 0.0,
        arrival_time_s: 10.0,
        end_time_s: 20.0,
        adv: 10_000.0,
        daily_volatility: 0.02,
    };
    let overfill = vec![ChildFill {
        timestamp_s: 15.0,
        qty: 150.0, // exceeds target_qty=100
        price: 50.1,
        venue: "XNAS".into(),
        commission: 1.0,
        fee: 0.0,
        mid_at_fill: 50.0,
        spread_at_fill: 0.02,
    }];
    assert!(compute_implementation_shortfall(&bad_order, &overfill).is_err());

    // 4. Irregular-timestamp TWAP weighting
    let irreg = vec![
        MarketBar { timestamp_s: 0.0, price: 100.0, volume: 100.0, mid: 100.0 },
        MarketBar { timestamp_s: 300.0, price: 104.0, volume: 100.0, mid: 104.0 },
        MarketBar { timestamp_s: 400.0, price: 104.0, volume: 100.0, mid: 104.0 },
    ];
    // Bar 0 holds for 300s at 100.0, Bar 1 holds for 100s at 104.0, Bar 2 at end_s=400 gets tail dt=100s at 104.0
    // Let's check exact duration weighted formula: (300*100 + 100*104 + 100*104) / 500 = 101.6
    let twap = compute_twap(&irreg, 0.0, 400.0).unwrap();
    assert_close(twap, 101.6, 1e-12, 1e-12, "irregular TWAP");
}
