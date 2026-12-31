#!/usr/bin/env python3
"""
Independent Python/NumPy numerical parity verifier and same-host multi-iteration benchmark harness
comparing:
  1. Rust release binary (target/release/tca bench)
  2. Clang -O3 C99 reference kernel (benchmarks/reference.c)
  3. Python / NumPy reference implementation (this script)

Writes measured timings, speedups, and checksum parity diagnostics to benchmarks/results.json.
"""

from __future__ import annotations

import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = ROOT / "target" / "release" / "tca"
C_SRC = ROOT / "benchmarks" / "reference.c"
C_BIN = ROOT / "benchmarks" / "reference_bin"
OUT_JSON = ROOT / "benchmarks" / "results.json"


def det_u01_scalar(idx: int) -> float:
    x = (idx * 1664525 + 1013904223) & 0xFFFFFFFF
    y = (x * 22695477 + 1) & 0xFFFFFFFF
    return y / 4294967296.0


def det_u01_vec(indices: np.ndarray) -> np.ndarray:
    idx = indices.astype(np.uint64)
    x = (idx * np.uint64(1664525) + np.uint64(1013904223)) & np.uint64(0xFFFFFFFF)
    y = (x * np.uint64(22695477) + np.uint64(1)) & np.uint64(0xFFFFFFFF)
    return y.astype(np.float64) / 4294967296.0


def build_tape() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    m = 390
    idx = np.arange(m, dtype=np.uint64)
    u = det_u01_vec(10000 + idx) - 0.5
    mids = 150.0 * np.exp(np.cumsum(0.00005 + 0.0014 * u))
    frac = np.arange(m, dtype=np.float64) / (m - 1)
    u_shape = 1.0 + 1.8 * (2.0 * frac - 1.0) ** 2
    vols = 18000.0 * u_shape * (0.85 + 0.30 * det_u01_vec(20000 + idx))
    prices = mids * (1.0 + 0.0002 * (det_u01_vec(30000 + idx) - 0.5))
    times = np.arange(m, dtype=np.float64) * 60.0
    return times, prices, vols, mids


def workload_perold_blotter_tca() -> float:
    times, prices, vols, mids = build_tape()
    m = 390
    n_orders = 2000
    k_fills = 25
    close_price = float(prices[-1])

    tot_dec_notional = 0.0
    tot_delay = 0.0
    tot_exec = 0.0
    tot_opp = 0.0
    tot_is = 0.0
    sum_arr_slip = 0.0
    sum_pwp_slip = 0.0
    sum_ivwap_slip = 0.0
    sum_twap_slip = 0.0

    v_qty = np.zeros(4)
    v_notional = np.zeros(4)
    v_eff_num = np.zeros(4)
    v_q_num = np.zeros(4)
    v_mo_s_num = np.zeros(4)
    v_fees = np.zeros(4)
    v_comms = np.zeros(4)

    mults = np.array([0.55, 0.45, 0.25, 0.15])
    fee_rates = np.array([0.0028, -0.0012, 0.0009, 0.0004])
    k_arr = np.arange(k_fills, dtype=np.int64)

    # Precomputed cumulative sums for fast vectorized tape queries
    pv_cum = np.concatenate(([0.0], np.cumsum(prices * vols)))
    v_cum = np.concatenate(([0.0], np.cumsum(vols)))

    for o in range(n_orders):
        base = 100000 + o * 64
        s = 1.0 if (o & 1) == 0 else -1.0
        arr_bar = 5 + (o % 220)
        dur_bars = 20 + (o % 100)
        end_bar = min(arr_bar + dur_bars, 385)
        dec_bar = max(arr_bar - 2, 0)

        target_qty = 10000.0 + 40000.0 * det_u01_scalar(base)
        fill_frac = 0.80 + 0.20 * det_u01_scalar(base + 1)
        total_fill_qty = target_qty * fill_frac
        qty_each = total_fill_qty / k_fills

        p0 = float(mids[dec_bar])
        p_arr = float(mids[arr_bar])

        f_bars = arr_bar + ((end_bar - arr_bar) * k_arr) // (k_fills - 1)
        m_fills = mids[f_bars]
        v_idxs = (o + k_arr) & 3
        exec_ps = m_fills + s * mults[v_idxs] * 0.04
        fees = fee_rates[v_idxs] * qty_each
        comms = 0.003 * qty_each

        exec_notional = float(np.sum(qty_each * exec_ps))
        explicit_cost = float(np.sum(fees)) + comms * k_fills

        fut_idx = np.minimum(f_bars + 1, m - 1)
        fut_mids = mids[fut_idx]
        effs = 20000.0 * s * (exec_ps - m_fills) / m_fills
        q_sps = 10000.0 * 0.04 / m_fills
        mo_s = 10000.0 * s * (fut_mids - m_fills) / m_fills

        np.add.at(v_qty, v_idxs, qty_each)
        np.add.at(v_notional, v_idxs, qty_each * exec_ps)
        np.add.at(v_eff_num, v_idxs, qty_each * effs)
        np.add.at(v_q_num, v_idxs, qty_each * q_sps)
        np.add.at(v_mo_s_num, v_idxs, qty_each * mo_s)
        np.add.at(v_fees, v_idxs, fees)
        np.add.at(v_comms, v_idxs, comms)

        p_bar = exec_notional / total_fill_qty
        unfilled = max(target_qty - total_fill_qty, 0.0)
        paper_pnl = s * target_qty * (close_price - p0)
        actual_pnl = s * total_fill_qty * (close_price - p_bar) - explicit_cost

        tot_dec_notional += target_qty * p0
        tot_delay += s * total_fill_qty * (p_arr - p0)
        tot_exec += s * total_fill_qty * (p_bar - p_arr)
        tot_opp += s * unfilled * (close_price - p0)
        tot_is += paper_pnl - actual_pnl

        ivwap = float((pv_cum[end_bar + 1] - pv_cum[arr_bar]) / (v_cum[end_bar + 1] - v_cum[arr_bar]))
        twap = float(np.mean(prices[arr_bar : end_bar + 1]))

        rem = total_fill_qty / 0.20
        pwp_pv = 0.0
        pwp_v = 0.0
        for b in range(arr_bar, m):
            vb = float(vols[b])
            take = vb if vb < rem else rem
            pwp_pv += float(prices[b]) * take
            pwp_v += take
            rem -= take
            if rem <= 1e-12:
                break
        pwp = pwp_pv / pwp_v

        sum_arr_slip += 10000.0 * s * (p_bar - p_arr) / p_arr
        sum_pwp_slip += 10000.0 * s * (p_bar - pwp) / pwp
        sum_ivwap_slip += 10000.0 * s * (p_bar - ivwap) / ivwap
        sum_twap_slip += 10000.0 * s * (p_bar - twap) / twap

    bps = 10000.0 / tot_dec_notional
    eff_bps = v_eff_num / v_qty
    q_bps = v_q_num / v_qty
    short_mo = v_mo_s_num / v_qty
    fee_bps = 10000.0 * v_fees / v_notional
    comm_bps = 10000.0 * v_comms / v_notional
    all_in = 0.5 * eff_bps + fee_bps + comm_bps
    half_q = np.maximum(0.5 * q_bps, 0.25)
    tox_sum = float(np.sum(short_mo / half_q + all_in))

    return (
        (tot_is + tot_delay + tot_exec + tot_opp) * bps
        + (sum_arr_slip + sum_pwp_slip + sum_ivwap_slip + sum_twap_slip) / n_orders
        + tox_sum
    )


def acosh_1_plus_py(u: float) -> float:
    if u <= 0.0:
        return 0.0
    if u > 1e100:
        return math.log(2.0 * u)
    return math.log1p(u + math.sqrt(u * (2.0 + u)))


def workload_almgren_chriss_frontier() -> float:
    X = 500000.0
    T = 1.0
    N = 390
    sigma = 2.40
    gamma = 1.5e-7
    eta = 1.8e-6
    eps = 0.02
    tau = T / N
    eta_tilde = eta - 0.5 * gamma * tau
    base_cost = 0.5 * gamma * X * X + eps * X

    n_lam = 2000
    log_min = math.log(1e-9)
    log_max = math.log(1e-2)
    j_arr = np.arange(1, N, dtype=np.float64)
    k_arr = np.arange(1, N + 1, dtype=np.float64)
    rem_j = T - j_arr * tau
    rem_k = T - (k_arr - 0.5) * tau

    acc = 0.0
    for i in range(n_lam):
        lam = 0.0 if i == 0 else math.exp(log_min + ((i - 1) / (n_lam - 2)) * (log_max - log_min))
        kt_tilde = math.sqrt(lam * sigma * sigma / eta_tilde)
        k_tau = acosh_1_plus_py(0.5 * kt_tilde * kt_tilde * tau * tau)
        kappa = k_tau / tau
        kt = kappa * T

        if lam == 0.0 or kt < 1e-12:
            nk = X / N
            sum_n2 = N * nk * nk
            xj = X * (N - j_arr) / N
            sum_x2 = float(np.sum(xj * xj))
        else:
            if kt < 1e-6:
                a = kappa * rem_j
                xj = X * (a * (1.0 + a * a / 6.0)) / (kt * (1.0 + kt * kt / 6.0))
                h = 0.5 * k_tau
                c = kappa * rem_k
                nk = X * (2.0 * h * (1.0 + h * h / 6.0) * (1.0 + 0.5 * c * c)) / (kt * (1.0 + kt * kt / 6.0))
            else:
                den = -math.expm1(-2.0 * kt)
                a = kappa * rem_j
                xj = X * np.exp(a - kt) * (-np.expm1(-2.0 * a)) / den
                h = 0.5 * k_tau
                c = kappa * rem_k
                nk = X * np.exp(h + c - kt) * (-math.expm1(-2.0 * h)) * (1.0 + np.exp(-2.0 * c)) / den
            sum_x2 = float(np.sum(xj * xj))
            sum_n2 = float(np.sum(nk * nk))

        e_cost = base_cost + (eta_tilde / tau) * sum_n2
        std_dev = math.sqrt(sigma * sigma * tau * sum_x2)
        acc += (e_cost + 1e-3 * std_dev) * 1e-6

    # 500 time-varying Thomas tridiagonal solves
    f = np.arange(N, dtype=np.float64) / (N - 1)
    d = 2.0 * f - 1.0
    base_sigmas = 2.40 * (1.0 + 0.6 * d * d)
    base_etas = 1.8e-6 / (1.0 + 1.5 * d * d)
    alphas = base_etas / tau - 0.5 * gamma
    betas = base_sigmas[1:] ** 2 * tau
    m = N - 1
    n_tv = 500

    for i in range(n_tv):
        lam = math.exp(log_min + (i / (n_tv - 1)) * (log_max - log_min))
        diag = alphas[:-1] + alphas[1:] + lam * betas
        lower = np.empty(m)
        lower[0] = 0.0
        lower[1:] = -alphas[1:-1]
        upper = np.empty(m)
        upper[:-1] = -alphas[1:-1]
        upper[-1] = 0.0
        rhs = np.zeros(m)
        rhs[0] = alphas[0] * X

        # Exact Thomas sweep (scalar loop, matching C & Rust algorithm)
        for j in range(1, m):
            w = lower[j] / diag[j - 1]
            diag[j] -= w * upper[j - 1]
            rhs[j] -= w * rhs[j - 1]
        hold = np.empty(N + 1)
        hold[0] = X
        hold[N] = 0.0
        hold[m] = rhs[m - 1] / diag[m - 1]
        for j in range(m - 2, -1, -1):
            hold[j + 1] = (rhs[j] - upper[j] * hold[j + 2]) / diag[j]

        trades = hold[:-1] - hold[1:]
        temp_c = float(np.sum(alphas * trades * trades))
        var = float(np.sum(betas * hold[1:N] * hold[1:N]))
        acc += (base_cost + temp_c + 1e-3 * math.sqrt(var)) * 1e-6

    return acc


def pl_int1_np(u: np.ndarray, tau_0: float, gamma: float) -> np.ndarray:
    u_pos = np.maximum(u, 0.0)
    r = u_pos / tau_0
    if abs(gamma - 1.0) < 1e-8:
        return tau_0 * np.log1p(r)
    p = 1.0 - gamma
    return (tau_0 / p) * (np.power(1.0 + r, p) - 1.0)


def pl_int2_np(u: np.ndarray, tau_0: float, gamma: float) -> np.ndarray:
    u_pos = np.maximum(u, 0.0)
    r = u_pos / tau_0
    if abs(gamma - 1.0) < 1e-8:
        return tau_0 * ((u_pos + tau_0) * np.log1p(r) - u_pos)
    if abs(gamma - 2.0) < 1e-8:
        return tau_0 * (u_pos - tau_0 * np.log1p(r))
    p1 = 1.0 - gamma
    p2 = 2.0 - gamma
    return (tau_0 / p1) * ((tau_0 / p2) * (np.power(1.0 + r, p2) - 1.0) - u_pos)


def workload_impact_gatheral_kissell() -> float:
    acc = 0.0
    n_sched = 120
    n_steps = 120
    tau_0 = 30.0
    dt = 30.0
    kappa = 0.0045
    delta = 0.50
    c_perm = 0.30
    c_trans = 0.70
    offsets = np.array([0.0, 15.0, 60.0, 180.0, 600.0])
    times = np.arange(n_steps + 1, dtype=np.float64) * dt
    t_end = times[-1]
    k_idx = np.arange(n_steps, dtype=np.float64)

    # Precompute index matrices for lower-triangular O(N^2) vectorized Gatheral double integral
    j_mat, k_mat = np.tril_indices(n_steps, k=-1)
    d1 = times[j_mat + 1] - times[k_mat]
    d2 = times[j_mat + 1] - times[k_mat + 1]
    d3 = times[j_mat] - times[k_mat]
    d4 = times[j_mat] - times[k_mat + 1]

    for s_idx in range(n_sched):
        gamma_d = 0.52 + 0.004 * s_idx
        dr = 0.01 + 0.0005 * s_idx
        w = np.exp(-dr * k_idx)
        trades = (w / np.sum(w)) * 100000.0
        rates = trades / dt
        f_rates = kappa * np.power(rates, delta)

        ti_end = pl_int1_np(t_end - times[:-1], tau_0, gamma_d) - pl_int1_np(t_end - times[1:], tau_0, gamma_d)
        term_imp = float(np.sum(f_rates * (c_perm * dt + c_trans * ti_end)))

        self_i2 = float(pl_int2_np(np.array([dt]), tau_0, gamma_d)[0])
        perm_cost = float(np.sum(rates * f_rates)) * (0.5 * dt * dt) * c_perm
        trans_cost = float(np.sum(rates * f_rates)) * self_i2 * c_trans

        it_mat = (
            pl_int2_np(d1, tau_0, gamma_d)
            - pl_int2_np(d2, tau_0, gamma_d)
            - pl_int2_np(d3, tau_0, gamma_d)
            + pl_int2_np(d4, tau_0, gamma_d)
        )
        vf = rates[j_mat] * f_rates[k_mat]
        perm_cost += float(np.sum(vf)) * (dt * dt) * c_perm
        trans_cost += float(np.sum(vf * it_mat)) * c_trans

        t_evals = t_end + offsets[:, None]
        ti_rev = pl_int1_np(t_evals - times[:-1][None, :], tau_0, gamma_d) - pl_int1_np(
            t_evals - times[1:][None, :], tau_0, gamma_d
        )
        rev_sum = float(np.sum(f_rates[None, :] * (c_perm * dt + c_trans * ti_rev)))
        acc += (perm_cost + trans_cost) * 1e-5 + term_imp + rev_sum

    # Part B: 100 Kissell-Glantz I-Star LM calibrations on 300 observations each
    n_cal = 100
    n_obs = 300
    i_vec = np.arange(n_obs, dtype=np.uint64)

    for c in range(n_cal):
        ta1 = 6500.0 + 20.0 * c
        ta2 = 0.52 + 0.001 * (c % 15)
        ta3 = 0.94 + 0.005 * (c % 10)
        tb1 = 0.84 + 0.005 * (c % 12)
        ta4 = 0.45 + 0.01 * (c % 10)

        seeds = np.uint64(500000 + c * 1024) + i_vec * np.uint64(3)
        q = 0.005 + 0.145 * det_u01_vec(seeds)
        sig = 0.010 + 0.030 * det_u01_vec(seeds + np.uint64(1))
        pov = 0.03 + 0.32 * det_u01_vec(seeds + np.uint64(2))
        true_bps = ta1 * np.power(q, ta2) * np.power(sig, ta3) * (tb1 * np.power(pov, ta4) + (1.0 - tb1))
        noise = 0.25 * (det_u01_vec(seeds + np.uint64(777)) - 0.5)
        y = np.maximum(true_bps + noise, 0.05)

        ln_q = np.log(q)
        ln_s = np.log(sig)
        ln_p = np.log(pov)

        u = np.array([math.log(7500.0), math.log(0.50), math.log(1.00), math.log(0.88 / 0.12), math.log(0.50)])

        def decode(v: np.ndarray) -> tuple[float, float, float, float, float]:
            a1 = math.exp(min(max(float(v[0]), -20.0), 20.0))
            a2 = math.exp(min(max(float(v[1]), -6.0), 3.0))
            a3 = math.exp(min(max(float(v[2]), -6.0), 3.0))
            z = min(max(float(v[3]), -12.0), 12.0)
            b1 = 1.0 / (1.0 + math.exp(-z))
            a4 = math.exp(min(max(float(v[4]), -6.0), 3.0))
            return a1, a2, a3, b1, a4

        def eval_sse(v: np.ndarray) -> float:
            a1, a2, a3, b1, a4 = decode(v)
            pred = a1 * np.exp(a2 * ln_q + a3 * ln_s) * (b1 * np.exp(a4 * ln_p) + (1.0 - b1))
            r = pred - y
            return float(np.dot(r, r))

        damping = 1e-3
        cur_sse = eval_sse(u)

        for _ in range(40):
            a1, a2, a3, b1, a4 = decode(u)
            istar = a1 * np.exp(a2 * ln_q + a3 * ln_s)
            pp = np.exp(a4 * ln_p)
            pred = istar * (b1 * pp + (1.0 - b1))
            r = pred - y

            jac = np.column_stack(
                [
                    pred,
                    pred * a2 * ln_q,
                    pred * a3 * ln_s,
                    istar * (pp - 1.0) * b1 * (1.0 - b1),
                    istar * b1 * pp * a4 * ln_p,
                ]
            )
            jtj = jac.T @ jac
            jtr = jac.T @ r

            if float(np.max(np.abs(jtr))) < 1e-10:
                break

            accepted = False
            converged = False
            for _ in range(12):
                amat = jtj.copy()
                diag_scale = np.maximum(np.diag(amat), 1e-8)
                amat[np.diag_indices(5)] += damping * diag_scale
                try:
                    step = np.linalg.solve(amat, -jtr)
                except np.linalg.LinAlgError:
                    damping = min(damping * 5.0, 1e12)
                    continue
                uc = u + step
                csse = eval_sse(uc)
                if csse < cur_sse:
                    rel = (cur_sse - csse) / (cur_sse + 1e-15)
                    u = uc
                    cur_sse = csse
                    damping = max(damping * 0.3, 1e-12)
                    accepted = True
                    if rel < 1e-12 or float(np.linalg.norm(step)) < 1e-10:
                        converged = True
                    break
                damping = min(damping * 5.0, 1e12)
            if converged or not accepted:
                break

        a1, a2, a3, b1, a4 = decode(u)
        rmse = math.sqrt(cur_sse / n_obs)
        acc += a1 * 1e-3 + a2 + a3 + b1 + a4 + rmse

    return acc


def bench_python(iterations: int) -> dict:
    # Warmup
    workload_perold_blotter_tca()
    workload_almgren_chriss_frontier()
    workload_impact_gatheral_kissell()

    def time_fn(fn):
        runs = []
        chk = 0.0
        for _ in range(iterations):
            t0 = time.perf_counter()
            chk = fn()
            runs.append(round((time.perf_counter() - t0) * 1000.0, 4))
        return {"median_ms": round(statistics.median(runs), 4), "runs_ms": runs, "checksum": chk}

    return {
        "iterations": iterations,
        "workloads": {
            "perold_blotter_tca": time_fn(workload_perold_blotter_tca),
            "almgren_chriss_frontier": time_fn(workload_almgren_chriss_frontier),
            "impact_gatheral_kissell": time_fn(workload_impact_gatheral_kissell),
        },
    }


def get_cpu_brand() -> str:
    try:
        out = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or platform.machine()


def main() -> int:
    iterations = int(sys.argv[1]) if len(sys.argv) > 1 else 9
    if not RUST_BIN.exists():
        raise FileNotFoundError(f"Rust release binary not found at {RUST_BIN}; run cargo build --release first")

    # Compile Clang -O3 C reference kernel
    subprocess.run(["clang", "-O3", "-std=c99", str(C_SRC), "-lm", "-o", str(C_BIN)], check=True)

    rust_raw = subprocess.check_output([str(RUST_BIN), "bench", "--iterations", str(iterations)], text=True)
    c_raw = subprocess.check_output([str(C_BIN), str(iterations)], text=True)
    rust_res = json.loads(rust_raw)
    c_res = json.loads(c_raw)
    py_res = bench_python(iterations)

    rustc_ver = subprocess.check_output(["rustc", "--version"], text=True).strip()
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()

    summary = {
        "host": {
            "os": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(),
            "cpu": get_cpu_brand(),
            "rustc": rustc_ver,
            "clang": clang_ver,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
        },
        "iterations": iterations,
        "workloads": {},
    }

    all_ok = True
    for name in ("perold_blotter_tca", "almgren_chriss_frontier", "impact_gatheral_kissell"):
        rw = rust_res["workloads"][name]
        cw = c_res["workloads"][name]
        pw = py_res["workloads"][name]

        r_chk, c_chk, p_chk = float(rw["checksum"]), float(cw["checksum"]), float(pw["checksum"])
        denom = max(abs(r_chk), 1e-12)
        rel_rc = abs(r_chk - c_chk) / denom
        rel_rp = abs(r_chk - p_chk) / denom
        parity_ok = (rel_rc < 1e-8) and (rel_rp < 1e-8)
        if not parity_ok:
            all_ok = False

        summary["workloads"][name] = {
            "rust_median_ms": rw["median_ms"],
            "c_o3_median_ms": cw["median_ms"],
            "python_numpy_median_ms": pw["median_ms"],
            "speedup_vs_python": round(pw["median_ms"] / rw["median_ms"], 2),
            "speedup_vs_c_o3": round(cw["median_ms"] / rw["median_ms"], 2),
            "rust_runs_ms": rw["runs_ms"],
            "c_o3_runs_ms": cw["runs_ms"],
            "python_numpy_runs_ms": pw["runs_ms"],
            "checksum_rust": r_chk,
            "checksum_c_o3": c_chk,
            "checksum_python_numpy": p_chk,
            "rel_err_rust_vs_c": rel_rc,
            "rel_err_rust_vs_python": rel_rp,
            "parity_ok": parity_ok,
        }
        print(
            f"[{name}] Rust={rw['median_ms']:.2f}ms | C(-O3)={cw['median_ms']:.2f}ms | "
            f"Py/NumPy={pw['median_ms']:.2f}ms | vs Py={pw['median_ms']/rw['median_ms']:.1f}x | "
            f"rel_err(R/C)={rel_rc:.2e} rel_err(R/Py)={rel_rp:.2e} parity={parity_ok}"
        )

    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {OUT_JSON}")
    if not all_ok:
        print("ERROR: checksum parity check failed!", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
