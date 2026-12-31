#!/usr/bin/env python3
"""Local same-host kernel timings and independent empirical cross-checks."""

import ctypes as ct
import datetime as dt
import gzip
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import statsmodels.api as sm
from scipy.linalg import solve_banded

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
BIN = "target/release/tca"
TAPE = "data/btc.csv.gz"
PANEL = "data/ff49.csv.gz"
N = int(sys.argv[1]) if len(sys.argv) > 1 else 9
if not __debug__:
    raise RuntimeError("verification requires Python assertions")
assert 7 <= N <= 9
LIMIT = 1e-10


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def markout():
    values = []
    for ms in (1000, 10000, 60000):
        n = np.searchsorted(t, int(t[-1]) - ms, side="right")
        j = np.searchsorted(t, t[:n] + ms, side="right") - 1
        returns = (p[j] - p[:n]) / p[:n]
        values.append(10000 * np.sum(q[:n] * returns) / np.abs(q[:n]).sum())
    return values


def pressure():
    # The impulse recurrence is a lower bidiagonal linear system.
    ab = np.ones((2, len(t)))
    ab[1, :-1] = -np.exp((-np.log(2) / 10000) * np.diff(t))
    impulses = np.copysign(np.sqrt(np.abs(q)), q)
    z = solve_banded(
        (1, 0), ab, impulses, overwrite_ab=True, overwrite_b=True, check_finite=False
    )
    return [z[-1], np.sqrt(np.mean(z * z))]


def frontier():
    result = []
    for scale in (1, 10, 100):
        u = scale * var
        b = np.ones_like(u)
        c = np.ones_like(u)
        r = np.zeros_like(u)
        for _ in range(31):
            a = b + u
            x = 1 / (1 + a)
            b = a * x
            xx = x * x
            c = b * b + xx * c
            r = xx * (1 + r)
        result.extend((b.mean(), c.mean(), r.mean()))
    return result


def python_run(kernel):
    ref = kernel()
    ms = []
    for _ in range(N):
        start = time.perf_counter_ns()
        value = kernel()
        ms.append((time.perf_counter_ns() - start) / 1e6)
        assert value == ref
    return {"ms": ms, "checksum": ref}


def clang_run(name, inputs, size):
    func = getattr(lib, name)
    func.restype = ct.c_double
    func.argtypes = [ct.c_size_t] + [ct.c_void_p] * (len(inputs) + 1)
    out = np.zeros(size)
    args = [len(inputs[0]), *(v.ctypes.data for v in inputs), out.ctypes.data]
    func(*args)
    ref = out.tolist()
    ms = []
    for _ in range(N):
        ms.append(func(*args))
        assert out.tolist() == ref
    return {"ms": ms, "checksum": ref}


def verify_fit():
    frame = (
        pd.DataFrame({"q": q, "p": p})
        .groupby(t // 60000)
        .agg({"q": "sum", "p": "last"})
    )
    minute = frame.index.to_numpy()
    ret = 10000 * frame.p.pct_change().to_numpy()[1:-1]
    flow = frame.q.to_numpy()[1:-1]
    assert np.all(np.diff(minute) == 1)
    X = sm.add_constant(np.copysign(np.sqrt(np.abs(flow)), flow))
    model = sm.OLS(ret, X).fit()
    ids = minute[1:-1] // 60
    se = {f"hc{k}": getattr(model, f"HC{k}_se")[1] for k in range(4)}
    se["hac"] = model.get_robustcov_results(
        cov_type="HAC", maxlags=5, use_correction=False
    ).bse[1]
    se["crv1"] = model.get_robustcov_results(cov_type="cluster", groups=ids).bse[1]
    bread = np.linalg.inv(X.T @ X)
    scores, deletions = [], []
    for g in np.unique(ids):
        idx = ids == g
        x = X[idx]
        vals, vecs = np.linalg.eigh(np.eye(len(x)) - x @ bread @ x.T)
        adjusted = vecs @ ((vecs.T @ model.resid[idx]) / np.sqrt(vals))
        scores.append((bread @ x.T @ adjusted)[1])
        deletions.append(sm.OLS(ret[~idx], X[~idx]).fit().params[1] - model.params[1])
    se["crv2"] = np.linalg.norm(scores)
    se["crv3"] = np.linalg.norm(deletions) * np.sqrt(1 - 1 / len(deletions))
    results = {}
    for name in [*se, "bootstrap"]:
        fit = json.loads(command(BIN, "fit", TAPE, name))
        assert fit["n"] == len(ret)
        np.testing.assert_allclose(
            [fit["intercept_bps"], fit["slope"], fit["r_squared"]],
            [*model.params, model.rsquared],
            rtol=0,
            atol=LIMIT,
        )
        if name in se:
            assert abs(fit["slope_se"] - se[name]) <= LIMIT
        else:
            assert fit["slope_se"] > 0
        results[name] = fit["slope_se"]
    return {
        "minutes": len(ret),
        "clusters": len(np.unique(ids)),
        "slope": fit["slope"],
        "intercept": fit["intercept_bps"],
        "r_squared": fit["r_squared"],
        "slope_se": results,
        "max_reference_se_error": max(abs(results[k] - v) for k, v in se.items()),
    }


def compare(rust, clang, python):
    engines = {"rust": rust, "clang": clang, "python": python}
    for name, data in engines.items():
        assert len(data["ms"]) == N and min(data["ms"]) > 0
        data["median_ms"] = statistics.median(data["ms"])
        if name != "rust":
            data["speedup"] = data["median_ms"] / rust["median_ms"]
            delta = np.abs(np.array(data["checksum"]) - rust["checksum"])
            data["abs_errors"] = delta.tolist()
            data["max_abs_error"] = float(delta.max())
            assert data["max_abs_error"] <= LIMIT, (name, delta)
    print({k: round(v["median_ms"], 5) for k, v in engines.items()})
    return {"parity_ok": True, **engines}


def tables(data):
    rows = [
        "| Kernel | Rust ms | Clang ms | Python ms | vs Clang | vs Python | Max abs Δ C | Max abs Δ Python |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, w in data["workloads"].items():
        r, c, py = w["rust"], w["clang"], w["python"]
        rows.append(
            f"| {name} | {r['median_ms']:.4f} | {c['median_ms']:.4f} | {py['median_ms']:.4f} | "
            f"{c['speedup']:.2f}× | {py['speedup']:.2f}× | {c['max_abs_error']:.3e} | {py['max_abs_error']:.3e} |"
        )
    return "\n".join(rows)


hashes = {path: digest(path) for path in (TAPE, PANEL)}
assert (
    hashlib.sha256(gzip.decompress(Path(PANEL).read_bytes())).hexdigest()
    in Path("data/MANIFEST.md").read_text()
)
assert all(Path(p).stat().st_size <= 3000000 for p in hashes)
for sha in hashes.values():
    assert sha in Path("data/MANIFEST.md").read_text()
tape = pd.read_csv(TAPE)
t = np.ascontiguousarray(tape.timestamp_ms, dtype=np.uint64)
p = np.ascontiguousarray(tape.price, dtype=np.float64)
q = np.where(tape.side == "buy", tape.qty, -tape.qty)
panel = pd.read_csv(PANEL, index_col=0)
windows = np.lib.stride_tricks.sliding_window_view(panel.to_numpy().T, 20, axis=1)
var = np.ascontiguousarray(windows.var(axis=2, ddof=1).ravel())
assert len(t) == 200000 and panel.shape == (6748, 49) and len(var) == 329721
assert set(tape.side) == {"buy", "sell"} and (tape.qty > 0).all() and (p > 0).all()
assert panel.index.is_monotonic_increasing and panel.index.is_unique
assert (panel.index[0], panel.index[-1]) == (20000103, 20261030)
assert (t[0], t[-1]) == (1704067200000, 1704091011105)
assert np.isfinite(var).all() and np.all(t[1:] >= t[:-1])
flags = [
    "-std=c99",
    "-O3",
    "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native",
    "-ffp-contract=off",
    "-fno-math-errno",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-shared",
    "-fPIC",
    "-pthread",
]
so = "target/reference.so"
subprocess.run(["clang", *flags, "benchmarks/reference.c", "-o", so, "-lm"], check=True)
lib = ct.CDLL(str(ROOT / so))
rust = json.loads(command(BIN, "bench", "--iterations", str(N), TAPE, PANEL))
assert rust["trades"] == len(t) and rust["windows"] == len(var)
results = {}
for kernel, args, size in [
    (markout, [t, p, q], 3),
    (pressure, [t, q], 2),
    (frontier, [var], 9),
]:
    name = kernel.__name__
    print(name, end=" ", flush=True)
    results[name] = compare(
        rust["workloads"][name], clang_run(name, args, size), python_run(kernel)
    )

stats = json.loads(command(BIN, "tape", TAPE))
volume = np.abs(q).sum()
vwap = np.average(p, weights=np.abs(q))
np.testing.assert_allclose(
    [stats["volume"], stats["vwap"]], [volume, vwap], rtol=2e-12, atol=0
)
for i, ms in enumerate((1000, 10000, 60000)):
    assert (
        abs(
            stats["markout"][str(ms)]["bps"] - results["markout"]["rust"]["checksum"][i]
        )
        <= LIMIT
    )
    assert stats["markout"][str(ms)]["n"] == int((t <= int(t[-1]) - ms).sum())
host = {
    "os": platform.platform(),
    "arch": platform.machine(),
    "logical_cpus": os.cpu_count(),
}
if sys.platform == "darwin":
    host.update(
        cpu=command("sysctl", "-n", "machdep.cpu.brand_string"),
        memory_bytes=int(command("sysctl", "-n", "hw.memsize")),
    )
else:
    host["cpu"] = platform.processor()
data = {
    "utc": dt.datetime.now(dt.UTC).isoformat(),
    "host": host,
    "iterations": N,
    "warmups": 1,
    "timing": "In process, resident inputs, one untimed warmup, thread startup included",
    "native_threads": {"markout": 8, "pressure": 1, "frontier": 8},
    "checksums": {
        "markout": "qty-weighted signed bps at 1000, 10000, 60000 ms",
        "pressure": "terminal and RMS signed sqrt(BTC) state, 10000 ms half-life",
        "frontier": "mean peak, sum squared trades, sum squared holdings for 32 periods, scales 1, 10, 100, 20-session sample variances",
    },
    "sha256": hashes,
    "absolute_tolerance": LIMIT,
    "versions": {
        "rustc": command("rustc", "-V"),
        "clang": command("clang", "--version").splitlines()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "statsmodels": sm.__version__,
        "Rscript": shutil.which("Rscript"),
    },
    "rustflags": os.environ.get("RUSTFLAGS", ""),
    "clang_flags": flags,
    "empirical": {
        "tape": stats,
        "windows": len(var),
        "fit": verify_fit(),
        "mean_daily_sample_volatility": np.sqrt(var).mean(),
    },
    "workloads": results,
}


def receipt(d):
    host = d["host"]
    v = d["versions"]
    report = (
        f"{host['cpu']}, {host['os']}. {v['rustc'].split(' (')[0]}, "
        f"{v['clang'].split(' (')[0]}, Python {v['python']}, NumPy {v['numpy']}, SciPy {v['scipy']}."
        f" Median of {d['iterations']} runs after one warmup.\n\n" + tables(d)
    )
    if "replication" in d:
        report += (
            "\n\nIndependent repeat with the same data, code and flags.\n\n"
            + tables(d["replication"])
        )
    return report


print(tables(data))
record = Path("benchmarks/results.json")
readme = Path("README.md")
before, after = "<!-- timing-start -->", "<!-- timing-end -->"
prefix, body = readme.read_text().split(before)
old, suffix = body.split(after)
serialized = json.dumps(data, indent=2, allow_nan=False) + "\n"
if os.getenv("RECORD") == "1":
    record.write_text(serialized)
    readme.write_text(
        prefix
        + before
        + "\n"
        + receipt(json.loads(record.read_text()))
        + "\n"
        + after
        + suffix
    )
else:
    Path("target/results.json").write_text(serialized)
saved = json.loads(record.read_text())
assert readme.read_text().split(before)[1].split(after)[0].strip() == receipt(saved)
assert saved["sha256"] == hashes
runs = [saved]
if "replication" in saved:
    runs.append(saved["replication"])
for run in runs:
    assert run["workloads"].keys() == results.keys()
    for name, w in run["workloads"].items():
        assert w["parity_ok"] and len(w["rust"]["ms"]) == saved["iterations"]
        for engine in ("rust", "clang", "python"):
            ref = w[engine]
            assert (
                len(ref["ms"]) == saved["iterations"]
                and statistics.median(ref["ms"]) == ref["median_ms"]
            )
            np.testing.assert_allclose(
                results[name][engine]["checksum"], ref["checksum"], atol=LIMIT, rtol=0
            )
            if engine != "rust":
                assert ref["speedup"] == ref["median_ms"] / w["rust"]["median_ms"]
                delta = np.abs(np.array(ref["checksum"]) - w["rust"]["checksum"])
                assert (
                    delta.tolist() == ref["abs_errors"]
                    and delta.max() == ref["max_abs_error"] <= LIMIT
                )
