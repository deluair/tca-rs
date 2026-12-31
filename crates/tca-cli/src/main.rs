use serde::Deserialize;
use serde_json::{Value, json};
use std::{env, fs::File, hint::black_box, process, time::Instant};
use tca_core::{
    empirical::{Tape, batch_frontier, rolling_variances},
    inference::{Covariance::*, fit_impact},
    *,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Schedule {
    order: ParentOrder,
    fills: Vec<ChildFill>,
    #[serde(default)]
    bars: Vec<MarketBar>,
    pwp_rate: Option<f64>,
    auction_price: Option<f64>,
    horizons_s: Option<Vec<f64>>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Input {
    Book(Vec<Schedule>),
    Single(Box<Schedule>),
}

fn analyze(path: &str) -> Result<Value> {
    let input: Input = serde_json::from_reader(File::open(path)?)?;
    match input {
        Input::Single(s) => Ok(report(*s)?.0),
        Input::Book(book) => {
            let mut ids = std::collections::HashSet::new();
            let mut details = Vec::new();
            let mut orders = Vec::new();
            for s in book {
                if !ids.insert(s.order.order_id.clone()) {
                    return Err("duplicate parent order ID".into());
                }
                let (row, is) = report(s)?;
                details.push(row);
                orders.push(is);
            }
            Ok(json!({"orders":details,"portfolio":aggregate_portfolio_shortfall(&orders)?}))
        }
    }
}

fn report(s: Schedule) -> Result<(Value, ImplementationShortfall)> {
    if s.order.order_id.trim().is_empty() {
        return Err("missing order ID".into());
    }
    if s.bars.is_empty()
        && (s.horizons_s.is_some() || s.pwp_rate.is_some() || s.auction_price.is_some())
    {
        return Err("market bars required for benchmark options".into());
    }
    let is = compute_implementation_shortfall(&s.order, &s.fills)?;
    let mut out = json!({"shortfall":is});
    if !s.fills.is_empty() && !s.bars.is_empty() {
        let mut metrics =
            compute_benchmark_slippage(&s.order, &s.fills, &s.bars, s.pwp_rate.unwrap_or(0.2))?;
        if let Some(price) = s.auction_price {
            metrics.set_auction_price(price)?;
        }
        out["moc_source"] = json!(if s.auction_price.is_some() {
            "auction"
        } else {
            "last trade proxy"
        });
        out["benchmarks"] = json!(metrics);
        if let Some(h) = s.horizons_s {
            if h.windows(2).any(|w| w[0] >= w[1]) {
                return Err("horizons must increase".into());
            }
            out["reversion"] = json!(compute_post_trade_reversion(
                &s.order, &s.fills, &s.bars, &h
            )?);
            let tagged: Vec<_> = s.fills.into_iter().map(|f| (s.order.side, f)).collect();
            out["venues"] = json!(compute_venue_toxicity(
                &tagged,
                &s.bars,
                h[0],
                *h.last().unwrap()
            )?);
        }
    }
    Ok((out, is))
}

fn describe(t: &Tape) -> Result<Value> {
    let (volume, vwap) = t.volume_vwap();
    let mut out = json!({"rows":t.rows(),"skipped":t.skipped,"volume":volume,"vwap":vwap});
    for ms in [1000, 10000, 60000] {
        if let Ok((n, bps)) = t.markout(ms) {
            out["markout"][ms.to_string()] = json!({"n":n,"bps":bps});
        }
    }
    Ok(out)
}

fn fit(t: &Tape, method: &str) -> Result<Value> {
    let (x, y, ids) = t.minute_flows();
    let cov = match method {
        "hc0" => HC0,
        "hc1" => HC1,
        "hc2" => HC2,
        "hc3" => HC3,
        "crv1" => CRV1(&ids),
        "crv2" => CRV2(&ids),
        "crv3" => CRV3(&ids),
        "hac" => Bartlett(5),
        "bootstrap" => Pairs {
            draws: 999,
            seed: 42,
        },
        _ => return Err("unknown covariance".into()),
    };
    Ok(json!(fit_impact(&x, &y, cov)?))
}

fn time<const N: usize>(
    runs: usize,
    mut kernel: impl FnMut() -> Result<[f64; N]>,
) -> Result<Value> {
    let expected = black_box(kernel()?);
    let mut ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        let result = black_box(kernel()?);
        ms.push(start.elapsed().as_secs_f64() * 1e3);
        if result != expected || !result.iter().all(|v| v.is_finite()) {
            return Err("unstable checksum".into());
        }
    }
    Ok(json!({"ms":ms,"checksum":expected.as_slice()}))
}

fn bench(runs: usize, tape: &str, panel: &str) -> Result<Value> {
    if !(7..=9).contains(&runs) {
        return Err("use 7 to 9 iterations".into());
    }
    let t = Tape::read(tape)?;
    let vars = rolling_variances(panel, 20)?;
    let mark = time(runs, || {
        let t = black_box(&t);
        t.markouts([1000, 10000, 60000])
    })?;
    let pressure = time(runs, || black_box(&t).pressure(10000.0))?;
    let ac = time(runs, || {
        let v = black_box(&vars);
        let values = batch_frontier(v, 32, [1.0, 10.0, 100.0])?;
        Ok(std::array::from_fn::<_, 9, _>(|i| values[i / 3][i % 3]))
    })?;
    Ok(
        json!({"trades":t.rows(),"windows":vars.len(),"workloads":{"markout":mark,"pressure":pressure,"frontier":ac}}),
    )
}
fn cmd_ac(args: &[String]) -> Result<()> {
    if !args.len().is_multiple_of(2) {
        return Err("missing option value".into());
    }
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
            "--shares" => shares = args[i + 1].parse()?,
            "--horizon" => horizon = args[i + 1].parse()?,
            "--steps" => steps = args[i + 1].parse()?,
            "--sigma" => sigma = args[i + 1].parse()?,
            "--gamma" => gamma = args[i + 1].parse()?,
            "--eta" => eta = args[i + 1].parse()?,
            "--epsilon" => epsilon = args[i + 1].parse()?,
            "--lambda" => lambda = args[i + 1].parse()?,
            _ => return Err("unknown ac option".into()),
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
    let traj = solve_almgren_chriss(&params, lambda)?;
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
    Ok(())
}

fn run(args: &[String]) -> Result<()> {
    let tape = "data/btc.csv.gz";
    let panel = "data/ff49.csv.gz";
    let value = match args {
        [] => return usage(),
        [cmd] if ["-h", "--help", "help"].contains(&cmd.as_str()) => return usage(),
        [cmd, rest @ ..] if cmd == "ac" => return cmd_ac(rest),
        [cmd, path] if cmd == "analyze" => analyze(path)?,
        [cmd, path] if cmd == "tape" => describe(&Tape::read(path)?)?,
        [cmd, path, method] if cmd == "fit" => fit(&Tape::read(path)?, method)?,
        [cmd] if cmd == "demo" => describe(&Tape::read(tape)?)?,
        [cmd] if cmd == "bench" => bench(9, tape, panel)?,
        [cmd, opt, n] if cmd == "bench" && opt == "--iterations" => bench(n.parse()?, tape, panel)?,
        [cmd, opt, n, t, p] if cmd == "bench" && opt == "--iterations" => bench(n.parse()?, t, p)?,
        _ => return Err("invalid arguments, see tca --help".into()),
    };
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

fn usage() -> Result<()> {
    println!(
        "tca demo | tape TRADES | analyze SCHEDULE.json
tca fit TRADES hc0|hc1|hc2|hc3|crv1|crv2|crv3|hac|bootstrap
tca ac [--shares X --horizon T --steps N --sigma S --gamma G --eta E --epsilon C --lambda L]
tca bench [--iterations N [TRADES PANEL]]"
    );
    Ok(())
}

fn main() {
    if let Err(e) = run(&env::args().skip(1).collect::<Vec<_>>()) {
        eprintln!("tca: {e}");
        process::exit(2);
    }
}
