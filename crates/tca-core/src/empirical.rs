//! Validated tape and return-panel readers, and batched execution analytics.
use crate::Side;
use flate2::read::MultiGzDecoder;
use serde::Deserialize;
use std::{
    error::Error,
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn open(path: &Path) -> Result<Box<dyn Read>> {
    let f = BufReader::new(File::open(path)?);
    if path.extension().is_some_and(|x| x == "gz") {
        Ok(Box::new(MultiGzDecoder::new(f)))
    } else {
        Ok(Box::new(f))
    }
}

fn check_names(header: &csv::StringRecord) -> Result<()> {
    let mut seen = std::collections::HashSet::new();
    if header
        .iter()
        .any(|field| field.is_empty() || !seen.insert(field))
    {
        return Err("empty or duplicate CSV header".into());
    }
    Ok(())
}

fn missing(s: &str) -> bool {
    ["", "na", "nan", "null", "n/a", "."]
        .iter()
        .any(|k| s.eq_ignore_ascii_case(k))
}

fn number(s: &str) -> Result<Option<f64>> {
    let s = s.trim();
    if missing(s) {
        return Ok(None);
    }
    let x = s.parse::<f64>()?;
    if !x.is_finite() {
        return Err("non-finite observation".into());
    }
    Ok(Some(x))
}

#[derive(Deserialize)]
struct Print {
    timestamp_ms: Option<u64>,
    price: Option<f64>,
    qty: Option<f64>,
    side: Option<Side>,
}

#[derive(Debug)]
pub struct Tape {
    time: Vec<u64>,
    price: Vec<f64>,
    signed: Vec<f64>,
    pub skipped: usize,
}

impl Tape {
    pub fn read(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let reader = open(path)?;
        let mut tape = Self {
            time: Vec::new(),
            price: Vec::new(),
            signed: Vec::new(),
            skipped: 0,
        };
        let mut append = |p: Print| -> Result<()> {
            let (Some(t), Some(price), Some(q), Some(side)) =
                (p.timestamp_ms, p.price, p.qty, p.side)
            else {
                tape.skipped += 1;
                return Ok(());
            };
            if !price.is_finite()
                || !q.is_finite()
                || price <= 0.0
                || q <= 0.0
                || tape.time.last().is_some_and(|last| *last > t)
            {
                return Err("expected positive prices and quantities in timestamp order".into());
            }
            tape.time.push(t);
            tape.price.push(price);
            tape.signed.push(q * side.sign());
            Ok(())
        };
        let name = path.to_string_lossy();
        if name.trim_end_matches(".gz").ends_with(".json") {
            for p in serde_json::from_reader::<_, Vec<Print>>(reader)? {
                append(p)?;
            }
        } else {
            let mut csv = csv::ReaderBuilder::new()
                .trim(csv::Trim::All)
                .from_reader(reader);
            let header = csv.headers()?;
            check_names(header)?;
            let mut col = [0; 4];
            for (k, key) in ["timestamp_ms", "price", "qty", "side"].iter().enumerate() {
                col[k] = header
                    .iter()
                    .position(|x| x == *key)
                    .ok_or_else(|| format!("missing {key}"))?;
            }
            let mut row = csv::StringRecord::new();
            while csv.read_record(&mut row)? {
                let time = &row[col[0]];
                let side = match &row[col[3]] {
                    "buy" | "Buy" | "BUY" => Some(Side::Buy),
                    "sell" | "Sell" | "SELL" => Some(Side::Sell),
                    s if missing(s) => None,
                    _ => return Err("expected buy or sell".into()),
                };
                append(Print {
                    timestamp_ms: if missing(time) {
                        None
                    } else {
                        Some(time.parse()?)
                    },
                    price: number(&row[col[1]])?,
                    qty: number(&row[col[2]])?,
                    side,
                })?;
            }
        }
        if tape.time.is_empty() {
            return Err("empty tape".into());
        }
        let (volume, vwap) = tape.volume_vwap();
        if !volume.is_finite() || !vwap.is_finite() || vwap <= 0.0 {
            return Err("unrepresentable volume or VWAP".into());
        }
        Ok(tape)
    }

    pub fn rows(&self) -> usize {
        self.time.len()
    }

    pub fn volume_vwap(&self) -> (f64, f64) {
        let volume = self
            .signed
            .chunks(256)
            .map(|w| w.iter().map(|q| q.abs()).sum::<f64>())
            .sum::<f64>();
        let value = self
            .signed
            .chunks(256)
            .zip(self.price.chunks(256))
            .map(|(a, b)| a.iter().zip(b).map(|(q, p)| q.abs() * p).sum::<f64>())
            .sum::<f64>();
        (volume, value / volume)
    }

    /// Quantity-weighted signed last-trade returns. Exclude right-censored prints.
    pub fn markout(&self, ms: u64) -> Result<(usize, f64)> {
        let n = self.eligible(ms)?;
        let [sum, qty] = self.mark_range(ms, 0, n);
        Ok((n, 10000.0 * sum / qty))
    }

    fn eligible(&self, ms: u64) -> Result<usize> {
        let end = *self.time.last().ok_or("empty tape")?;
        if ms == 0 || ms > end - self.time[0] {
            return Err("horizon outside tape".into());
        }
        Ok(self.time.partition_point(|&t| t <= end - ms))
    }

    fn mark_range(&self, ms: u64, start: usize, end: usize) -> [f64; 2] {
        if start >= end {
            return [0.0; 2];
        }
        let mut j = self.time.partition_point(|&t| t <= self.time[start] + ms) - 1;
        let (mut total, mut qty) = (0.0, 0.0);
        for ((&t, &p), &q) in self.time[start..end]
            .iter()
            .zip(&self.price[start..])
            .zip(&self.signed[start..])
        {
            while j + 1 < self.time.len() && self.time[j + 1] <= t + ms {
                j += 1;
            }
            total += q * (self.price[j] - p) / p;
            qty += q.abs();
        }
        [total, qty]
    }

    pub fn markouts<const H: usize>(&self, horizons: [u64; H]) -> Result<[f64; H]> {
        let mut ends = [0; H];
        for i in 0..H {
            ends[i] = self.eligible(horizons[i])?;
        }
        let common = ends.iter().copied().min().unwrap_or(0);
        let parts = split(self.rows(), |a, b| {
            let mut out = [[0.0; 2]; H];
            let end = b.min(common);
            if a < end {
                let mut j =
                    horizons.map(|ms| self.time.partition_point(|&t| t <= self.time[a] + ms) - 1);
                // Several prints can share a millisecond. Advance the lookup
                // cursors once for that timestamp, retaining each fill price.
                let mut previous = self.time[a];
                let mut future = j.map(|idx| self.price[idx]);
                let mut volume = 0.0;
                for ((&t, &p), &q) in self.time[a..end]
                    .iter()
                    .zip(&self.price[a..])
                    .zip(&self.signed[a..])
                {
                    let weight = q / p;
                    volume += q.abs();
                    if previous != t {
                        for k in 0..H {
                            let target = t + horizons[k];
                            while j[k] + 1 < self.time.len() && self.time[j[k] + 1] <= target {
                                j[k] += 1;
                            }
                            future[k] = self.price[j[k]];
                        }
                        previous = t;
                    }
                    for k in 0..H {
                        out[k][0] += weight * (future[k] - p);
                    }
                }
                for pair in &mut out {
                    pair[1] = volume;
                }
            }
            if b > common {
                for k in 0..H {
                    let [s, q] = self.mark_range(horizons[k], a.max(common), b.min(ends[k]));
                    out[k][0] += s;
                    out[k][1] += q;
                }
            }
            out
        });
        Ok(std::array::from_fn(|i| {
            let [sum, qty] = parts
                .iter()
                .fold([0.0; 2], |[s, q], v| [s + v[i][0], q + v[i][1]]);
            10000.0 * sum / qty
        }))
    }

    /// Event impulses with exponential resilience. Return terminal and RMS state.
    pub fn pressure(&self, half_life_ms: f64) -> Result<[f64; 2]> {
        if !half_life_ms.is_finite() || half_life_ms <= 0.0 || self.time.is_empty() {
            return Err("invalid half life or empty tape".into());
        }
        let rate = -std::f64::consts::LN_2 / half_life_ms;
        if !rate.is_finite() {
            return Err("unrepresentable half life".into());
        }
        let (mut z, mut ss) = (0.0, 0.0);
        let table: [f64; 2048] = std::array::from_fn(|i| (rate * i as f64).exp());
        let mut prev = self.time[0];
        for (&t, &q) in self.time.iter().zip(&self.signed) {
            let dt = t - prev;
            let decay = if dt < table.len() as u64 {
                table[dt as usize]
            } else {
                (rate * dt as f64).exp()
            };
            z = z * decay + q.abs().sqrt().copysign(q);
            ss += z * z;
            prev = t;
        }
        if !ss.is_finite() {
            return Err("pressure overflow".into());
        }
        Ok([z, (ss / self.rows() as f64).sqrt()])
    }

    /// Signed square-root net flow, close-to-close change in bps, UTC hour label.
    /// Omit edge buckets and intervals following missing buckets.
    pub fn minute_flows(&self) -> (Vec<f64>, Vec<f64>, Vec<u64>) {
        let (mut x, mut y, mut hours) = (Vec::new(), Vec::new(), Vec::new());
        let mut prev = None;
        let mut rows = self.time.chunk_by(|a, b| a / 60000 == b / 60000).peekable();
        let mut start = 0;
        while let Some(chunk) = rows.next() {
            if rows.peek().is_none() {
                break;
            }
            let end = start + chunk.len();
            let minute = chunk[0] / 60000;
            let close = self.price[end - 1];
            if let Some((last, p)) = prev
                && last + 1 == minute
            {
                let q = self.signed[start..end].iter().sum::<f64>();
                x.push(q.abs().sqrt().copysign(q));
                y.push(10000.0 * (close - p) / p);
                hours.push(minute / 60);
            }
            start = end;
            prev = Some((minute, close));
        }
        (x, y, hours)
    }
}

/// Column-major sample variances for complete rolling windows. No forward filling.
pub fn rolling_variances(path: impl AsRef<Path>, window: usize) -> Result<Vec<f64>> {
    let mut csv = csv::Reader::from_reader(open(path.as_ref())?);
    let names = csv.headers()?;
    check_names(names)?;
    if window < 2 || names.len() < 2 || names.get(0) != Some("date") {
        return Err("expected date and return columns, window >= 2".into());
    }
    let mut cols = vec![Vec::new(); names.len() - 1];
    let mut last = 0_u32;
    for record in csv.records() {
        let row = record?;
        let date = row[0].parse::<u32>()?;
        if date <= last {
            return Err("non-increasing date".into());
        }
        last = date;
        for (s, col) in row.iter().skip(1).zip(&mut cols) {
            col.push(number(s)?.unwrap_or(f64::NAN));
        }
    }
    let mut out = Vec::new();
    for col in cols {
        for w in col.windows(window) {
            let mean = w.iter().sum::<f64>() / window as f64;
            if mean.is_nan() {
                continue;
            }
            let var = w.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (window - 1) as f64;
            if !var.is_finite() {
                return Err("overflow in variance".into());
            }
            out.push(var);
        }
    }
    if out.is_empty() {
        return Err("no complete windows".into());
    }
    Ok(out)
}

fn split<T: Send>(n: usize, work: impl Fn(usize, usize) -> T + Sync) -> Vec<T> {
    let workers = n.div_ceil(8192).clamp(1, 8);
    std::thread::scope(|scope| {
        let work = &work;
        let handles: Vec<_> = (0..workers - 1)
            .map(|i| {
                std::thread::Builder::new()
                    .stack_size(512 * 1024)
                    .spawn_scoped(scope, move || work(i * n / workers, (i + 1) * n / workers))
                    .expect("worker creation")
            })
            .collect();
        let last = work((workers - 1) * n / workers, n);
        handles
            .into_iter()
            .map(|h| h.join().unwrap())
            .chain([last])
            .collect()
    })
}

/// Batch discrete AC. The loss in units of eta_tilde/tau is the sum of squared
/// trade fractions plus scale * variance times squared post-trade holdings.
/// Each output triple averages peak fraction, squared trades and squared holdings.
pub fn batch_frontier<const K: usize>(
    vars: &[f64],
    steps: usize,
    scales: [f64; K],
) -> Result<[[f64; 3]; K]> {
    if vars.is_empty()
        || steps == 0
        || !scales.iter().all(|v| v.is_finite() && *v >= 0.0)
        || !vars.iter().all(|v| v.is_finite() && *v >= 0.0)
    {
        return Err("invalid batch frontier".into());
    }
    let parts = split(vars.len(), |start, end| {
        scales.map(|scale| moments(&vars[start..end], steps, scale))
    });
    let mut out = [[0.0; 3]; K];
    for part in parts {
        for (row, chunk) in out.iter_mut().zip(part) {
            for (v, x) in row.iter_mut().zip(chunk) {
                *v += x / vars.len() as f64;
            }
        }
    }
    if !out.iter().flatten().all(|v| v.is_finite()) {
        return Err("invalid frontier moments".into());
    }
    Ok(out)
}

fn moments(vars: &[f64], steps: usize, scale: f64) -> [f64; 3] {
    let mut totals = [0.0; 3];
    for chunk in vars.chunks(256) {
        let mut block = [[0.0; 256]; 3];
        for (i, &v) in chunk.iter().enumerate() {
            let u = v * scale;
            let (mut b, mut risk) = (1.0, 0.0);
            // Join two identical optimal subpaths. b is unit optimal loss,
            // c the endpoint coupling and risk = db/du by the envelope theorem.
            // The optimal inventory at the join is m. Differentiate c*m
            // before updating b, so each pass doubles the number of intervals.
            let mut c = 1.0;
            let mut dc = 0.0;
            for _ in 0..steps.trailing_zeros() {
                let m = c / (2.0 * b + u);
                dc = 2.0 * m * dc - m * m * (2.0 * risk + 1.0);
                c *= m;
                b -= c;
                risk -= dc;
            }
            let mut cost = b - u * risk;
            let base = 1 << steps.trailing_zeros();
            for _ in base..steps {
                let a = b + u;
                let x = 1.0 / (1.0 + a);
                b = a * x;
                cost = b * b + x * x * cost;
                risk = x * x * (1.0 + risk);
            }
            block[0][i] = b;
            block[1][i] = cost;
            block[2][i] = risk;
        }
        for (sum, col) in totals.iter_mut().zip(&block) {
            *sum += col[..chunk.len()].iter().sum::<f64>();
        }
    }
    totals
}
