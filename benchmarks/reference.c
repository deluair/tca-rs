/*
 * Independent Clang -O3 C99 reference implementation of the three tca-rs benchmark workloads:
 *   1. perold_blotter_tca      (2,000 orders x 25 fills = 50,000 fills, Perold IS + 6 benchmarks + venue toxicity)
 *   2. almgren_chriss_frontier (2,000 frontier trajectories x 390 steps + 500 time-varying Thomas tridiagonal solves)
 *   3. impact_gatheral_kissell (120 Gatheral 2010 O(N^2) schedules + 100 Kissell-Glantz I-Star LM calibrations)
 *
 * Compile: clang -O3 -std=c99 benchmarks/reference.c -lm -o benchmarks/reference_bin
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline double det_u01(uint64_t idx) {
    uint64_t x = (idx * 1664525ULL + 1013904223ULL) & 0xFFFFFFFFULL;
    uint64_t y = (x * 22695477ULL + 1ULL) & 0xFFFFFFFFULL;
    return (double)y / 4294967296.0;
}

typedef struct {
    double timestamp_s;
    double price;
    double volume;
    double mid;
} Bar;

static void build_tape(Bar *bars, int m) {
    double mid = 150.0;
    for (int i = 0; i < m; ++i) {
        double u = det_u01(10000ULL + (uint64_t)i) - 0.5;
        mid *= exp(0.00005 + 0.0014 * u);
        double frac = (double)i / (double)(m - 1);
        double d = 2.0 * frac - 1.0;
        double u_shape = 1.0 + 1.8 * d * d;
        double vol = 18000.0 * u_shape * (0.85 + 0.30 * det_u01(20000ULL + (uint64_t)i));
        double price = mid * (1.0 + 0.0002 * (det_u01(30000ULL + (uint64_t)i) - 0.5));
        bars[i].timestamp_s = (double)i * 60.0;
        bars[i].price = price;
        bars[i].volume = vol;
        bars[i].mid = mid;
    }
}

static inline double lookup_mid(const Bar *bars, int m, double t) {
    int lo = 0, hi = m;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (bars[mid].timestamp_s <= t) lo = mid + 1;
        else hi = mid;
    }
    return (lo == 0) ? bars[0].mid : bars[lo - 1].mid;
}

static volatile uint64_t g_bench_salt = 0;

__attribute__((noinline))
static double workload_perold_blotter_tca(void) {
    uint64_t salt = g_bench_salt;
    const int M = 390;
    const int N_ORDERS = 2000;
    const int K_FILLS = 25;
    Bar bars[390];
    build_tape(bars, M);
    if (salt == 0xFFFFFFFFFFFFFFFFULL) bars[0].price += 1.0;

    double close_price = bars[M - 1].price;
    double tot_dec_notional = 0.0;
    double tot_delay = 0.0, tot_exec = 0.0, tot_opp = 0.0, tot_is = 0.0;
    double sum_arr_slip = 0.0, sum_pwp_slip = 0.0, sum_ivwap_slip = 0.0, sum_twap_slip = 0.0;

    /* 4 venues: 0=XNAS, 1=XNYS, 2=IEXG, 3=DARK */
    double v_qty[4] = {0}, v_notional[4] = {0}, v_eff_num[4] = {0}, v_q_num[4] = {0};
    double v_mo_s_num[4] = {0}, v_fees[4] = {0}, v_comms[4] = {0};

    for (int o = 0; o < N_ORDERS; ++o) {
        uint64_t base = 100000ULL + (uint64_t)o * 64ULL;
        double s = ((o & 1) == 0) ? 1.0 : -1.0;
        int arr_bar = 5 + (o % 220);
        int dur_bars = 20 + (o % 100);
        int end_bar = arr_bar + dur_bars;
        if (end_bar > 385) end_bar = 385;
        int dec_bar = (arr_bar >= 2) ? (arr_bar - 2) : 0;

        double target_qty = 10000.0 + 40000.0 * det_u01(base);
        double fill_frac = 0.80 + 0.20 * det_u01(base + 1);
        double total_fill_qty = target_qty * fill_frac;
        double qty_each = total_fill_qty / (double)K_FILLS;

        double p0 = bars[dec_bar].mid;
        double p_arr = bars[arr_bar].mid;
        double exec_notional = 0.0;
        double explicit_cost = 0.0;

        for (int k = 0; k < K_FILLS; ++k) {
            int f_bar = arr_bar + ((end_bar - arr_bar) * k) / (K_FILLS - 1);
            double m_fill = bars[f_bar].mid;
            double spread = 0.04;
            int v_idx = (o + k) & 3;
            double mult = (v_idx == 0) ? 0.55 : (v_idx == 1) ? 0.45 : (v_idx == 2) ? 0.25 : 0.15;
            double exec_p = m_fill + s * mult * spread;
            double fee = ((v_idx == 0) ? 0.0028 : (v_idx == 1) ? -0.0012 : (v_idx == 2) ? 0.0009 : 0.0004) * qty_each;
            double comm = 0.003 * qty_each;

            exec_notional += qty_each * exec_p;
            explicit_cost += comm + fee;

            double fut_s = lookup_mid(bars, M, bars[f_bar].timestamp_s + 60.0);
            double eff = 20000.0 * s * (exec_p - m_fill) / m_fill;
            double q_sp = 10000.0 * spread / m_fill;
            double mo_s = 10000.0 * s * (fut_s - m_fill) / m_fill;

            v_qty[v_idx] += qty_each;
            v_notional[v_idx] += qty_each * exec_p;
            v_eff_num[v_idx] += qty_each * eff;
            v_q_num[v_idx] += qty_each * q_sp;
            v_mo_s_num[v_idx] += qty_each * mo_s;
            v_fees[v_idx] += fee;
            v_comms[v_idx] += comm;
        }

        double p_bar = exec_notional / total_fill_qty;
        double unfilled = target_qty - total_fill_qty;
        if (unfilled < 0.0) unfilled = 0.0;
        double paper_pnl = s * target_qty * (close_price - p0);
        double actual_pnl = s * total_fill_qty * (close_price - p_bar) - explicit_cost;

        tot_dec_notional += target_qty * p0;
        tot_delay += s * total_fill_qty * (p_arr - p0);
        tot_exec += s * total_fill_qty * (p_bar - p_arr);
        tot_opp += s * unfilled * (close_price - p0);
        tot_is += (paper_pnl - actual_pnl);

        /* Interval VWAP & TWAP over [arr_bar..=end_bar] */
        double iv_pv = 0.0, iv_v = 0.0, tw_sum = 0.0, tw_dt = 0.0;
        for (int b = arr_bar; b <= end_bar; ++b) {
            iv_pv += bars[b].price * bars[b].volume;
            iv_v += bars[b].volume;
            double dt = (b < end_bar) ? (bars[b + 1].timestamp_s - bars[b].timestamp_s)
                                      : (bars[b].timestamp_s - bars[b - 1].timestamp_s);
            tw_sum += bars[b].price * dt;
            tw_dt += dt;
        }
        double ivwap = iv_pv / iv_v;
        double twap = tw_sum / tw_dt;

        /* PWP20 */
        double rem = total_fill_qty / 0.20;
        double pwp_pv = 0.0, pwp_v = 0.0;
        for (int b = arr_bar; b < M; ++b) {
            double take = (bars[b].volume < rem) ? bars[b].volume : rem;
            pwp_pv += bars[b].price * take;
            pwp_v += take;
            rem -= take;
            if (rem <= 1e-12) break;
        }
        double pwp = pwp_pv / pwp_v;

        sum_arr_slip += 10000.0 * s * (p_bar - p_arr) / p_arr;
        sum_pwp_slip += 10000.0 * s * (p_bar - pwp) / pwp;
        sum_ivwap_slip += 10000.0 * s * (p_bar - ivwap) / ivwap;
        sum_twap_slip += 10000.0 * s * (p_bar - twap) / twap;
    }

    double bps = 10000.0 / tot_dec_notional;
    double tox_sum = 0.0;
    for (int v = 0; v < 4; ++v) {
        double eff_bps = v_eff_num[v] / v_qty[v];
        double q_bps = v_q_num[v] / v_qty[v];
        double short_mo = v_mo_s_num[v] / v_qty[v];
        double fee_bps = 10000.0 * v_fees[v] / v_notional[v];
        double comm_bps = 10000.0 * v_comms[v] / v_notional[v];
        double all_in = 0.5 * eff_bps + fee_bps + comm_bps;
        double half_q = 0.5 * q_bps;
        if (half_q < 0.25) half_q = 0.25;
        tox_sum += (short_mo / half_q) + all_in;
    }

    return (tot_is + tot_delay + tot_exec + tot_opp) * bps
        + (sum_arr_slip + sum_pwp_slip + sum_ivwap_slip + sum_twap_slip) / (double)N_ORDERS
        + tox_sum;
}

static inline double acosh_1_plus_c(double u) {
    if (u <= 0.0) return 0.0;
    if (u > 1e100) return log(2.0 * u);
    return log1p(u + sqrt(u * (2.0 + u)));
}

static inline double sinh_ratio_c(double a, double b) {
    if (a <= 0.0) return 0.0;
    if (b < 1e-6) {
        return (a * (1.0 + a * a / 6.0)) / (b * (1.0 + b * b / 6.0));
    }
    return exp(a - b) * (-expm1(-2.0 * a)) / (-expm1(-2.0 * b));
}

static inline double trade_weight_c(double h, double c, double b) {
    if (b < 1e-6) {
        return (2.0 * h * (1.0 + h * h / 6.0) * (1.0 + 0.5 * c * c)) / (b * (1.0 + b * b / 6.0));
    }
    return exp(h + c - b) * (-expm1(-2.0 * h)) * (1.0 + exp(-2.0 * c)) / (-expm1(-2.0 * b));
}

__attribute__((noinline))
static double workload_almgren_chriss_frontier(void) {
    uint64_t salt = g_bench_salt;
    const double X = (salt == 0xFFFFFFFFFFFFFFFFULL) ? 500001.0 : 500000.0;
    const double T = 1.0, sigma = 2.40, gamma = 1.5e-7, eta = 1.8e-6, eps = 0.02;
    const int N = 390;
    const double tau = T / (double)N;
    const double eta_tilde = eta - 0.5 * gamma * tau;
    const double base_cost = 0.5 * gamma * X * X + eps * X;

    const int N_LAM = 2000;
    const double log_min = log(1e-9), log_max = log(1e-2);
    double acc = 0.0;

    for (int i = 0; i < N_LAM; ++i) {
        double lam = (i == 0) ? 0.0 : exp(log_min + ((double)(i - 1) / (double)(N_LAM - 2)) * (log_max - log_min));
        double kt_tilde = sqrt(lam * sigma * sigma / eta_tilde);
        double k_tau = acosh_1_plus_c(0.5 * kt_tilde * kt_tilde * tau * tau);
        double kappa = k_tau / tau;
        double kt = kappa * T;

        double sum_n2 = 0.0, sum_x2 = 0.0;
        if (lam == 0.0 || kt < 1e-12) {
            double nk = X / (double)N;
            sum_n2 = (double)N * nk * nk;
            for (int j = 1; j < N; ++j) {
                double xj = X * (double)(N - j) / (double)N;
                sum_x2 += xj * xj;
            }
        } else {
            double h = 0.5 * k_tau;
            for (int j = 1; j < N; ++j) {
                double xj = X * sinh_ratio_c(kappa * (T - (double)j * tau), kt);
                sum_x2 += xj * xj;
            }
            for (int k = 1; k <= N; ++k) {
                double c = kappa * (T - ((double)k - 0.5) * tau);
                double nk = X * trade_weight_c(h, c, kt);
                sum_n2 += nk * nk;
            }
        }
        double e_cost = base_cost + (eta_tilde / tau) * sum_n2;
        double std_dev = sqrt(sigma * sigma * tau * sum_x2);
        acc += (e_cost + 1e-3 * std_dev) * 1e-6;
    }

    /* 500 time-varying Thomas tridiagonal solves */
    double base_sigmas[390], alphas[390];
    for (int k = 0; k < N; ++k) {
        double f = (double)k / (double)(N - 1);
        double d = 2.0 * f - 1.0;
        double u_vol = 1.0 + 1.5 * d * d;
        double vol_mult = 1.0 + 0.6 * d * d;
        base_sigmas[k] = 2.40 * vol_mult;
        double eta_k = 1.8e-6 / u_vol;
        alphas[k] = eta_k / tau - 0.5 * gamma;
    }

    double diag[389], upper[389], lower[389], rhs[389], hold[391];
    const int N_TV = 500;
    const int M = N - 1;
    for (int i = 0; i < N_TV; ++i) {
        double lam = exp(log_min + ((double)i / (double)(N_TV - 1)) * (log_max - log_min));
        for (int j = 0; j < M; ++j) {
            double al = alphas[j], ar = alphas[j + 1];
            double beta = base_sigmas[j + 1] * base_sigmas[j + 1] * tau;
            diag[j] = al + ar + lam * beta;
            lower[j] = (j == 0) ? 0.0 : -al;
            upper[j] = (j + 1 == M) ? 0.0 : -ar;
            rhs[j] = 0.0;
        }
        rhs[0] = alphas[0] * X;
        for (int j = 1; j < M; ++j) {
            double w = lower[j] / diag[j - 1];
            diag[j] -= w * upper[j - 1];
            rhs[j] -= w * rhs[j - 1];
        }
        hold[0] = X;
        hold[N] = 0.0;
        hold[M] = rhs[M - 1] / diag[M - 1];
        for (int j = M - 2; j >= 0; --j) {
            hold[j + 1] = (rhs[j] - upper[j] * hold[j + 2]) / diag[j];
        }
        double temp_c = 0.0, var = 0.0;
        for (int k = 0; k < N; ++k) {
            double nk = hold[k] - hold[k + 1];
            temp_c += alphas[k] * nk * nk;
        }
        for (int j = 1; j < N; ++j) {
            var += base_sigmas[j] * base_sigmas[j] * tau * hold[j] * hold[j];
        }
        double e_cost = base_cost + temp_c;
        acc += (e_cost + 1e-3 * sqrt(var)) * 1e-6;
    }

    return acc;
}

static inline double pl_int1(double u, double tau_0, double gamma) {
    if (u <= 0.0) return 0.0;
    double r = u / tau_0;
    if (fabs(gamma - 1.0) < 1e-8) return tau_0 * log1p(r);
    double p = 1.0 - gamma;
    return (tau_0 / p) * (pow(1.0 + r, p) - 1.0);
}

static inline double pl_int2(double u, double tau_0, double gamma) {
    if (u <= 0.0) return 0.0;
    double r = u / tau_0;
    if (fabs(gamma - 1.0) < 1e-8) return tau_0 * ((u + tau_0) * log1p(r) - u);
    if (fabs(gamma - 2.0) < 1e-8) return tau_0 * (u - tau_0 * log1p(r));
    double p1 = 1.0 - gamma, p2 = 2.0 - gamma;
    return (tau_0 / p1) * ((tau_0 / p2) * (pow(1.0 + r, p2) - 1.0) - u);
}

static int solve_5x5(double a[25], double b[5], double x[5]) {
    const int m = 5;
    for (int col = 0; col < m; ++col) {
        int piv = col;
        double mx = fabs(a[col * m + col]);
        for (int row = col + 1; row < m; ++row) {
            double v = fabs(a[row * m + col]);
            if (v > mx) { mx = v; piv = row; }
        }
        if (mx < 1e-18 || !isfinite(mx)) return 0;
        if (piv != col) {
            for (int k = col; k < m; ++k) {
                double tmp = a[col * m + k]; a[col * m + k] = a[piv * m + k]; a[piv * m + k] = tmp;
            }
            double tb = b[col]; b[col] = b[piv]; b[piv] = tb;
        }
        double d = a[col * m + col];
        for (int row = col + 1; row < m; ++row) {
            double f = a[row * m + col] / d;
            if (f == 0.0) continue;
            for (int k = col; k < m; ++k) a[row * m + k] -= f * a[col * m + k];
            b[row] -= f * b[col];
        }
    }
    for (int row = m - 1; row >= 0; --row) {
        double s = b[row];
        for (int k = row + 1; k < m; ++k) s -= a[row * m + k] * x[k];
        x[row] = s / a[row * m + row];
        if (!isfinite(x[row])) return 0;
    }
    return 1;
}

static inline double clamp_d(double v, double lo, double hi) {
    return (v < lo) ? lo : (v > hi) ? hi : v;
}

__attribute__((noinline))
static double workload_impact_gatheral_kissell(void) {
    uint64_t salt = g_bench_salt;
    double acc = (salt == 0xFFFFFFFFFFFFFFFFULL) ? 1.0 : 0.0;
    const int N_SCHED = 120, N_STEPS = 120;
    const double tau_0 = 30.0, dt = 30.0, kappa = 0.0045, delta = 0.50, c_perm = 0.30, c_trans = 0.70;
    const double offsets[5] = {0.0, 15.0, 60.0, 180.0, 600.0};
    double rates[120], f_rates[120], times[121];
    for (int k = 0; k <= N_STEPS; ++k) times[k] = (double)k * dt;

    for (int s_idx = 0; s_idx < N_SCHED; ++s_idx) {
        double gamma_d = 0.52 + 0.004 * (double)s_idx;
        double dr = 0.01 + 0.0005 * (double)s_idx;
        double w_sum = 0.0;
        double w[120];
        for (int k = 0; k < N_STEPS; ++k) { w[k] = exp(-dr * (double)k); w_sum += w[k]; }
        for (int k = 0; k < N_STEPS; ++k) {
            double tr = (w[k] / w_sum) * 100000.0;
            rates[k] = tr / dt;
            f_rates[k] = kappa * pow(rates[k], delta);
        }

        double term_imp = 0.0;
        double t_end = times[N_STEPS];
        for (int k = 0; k < N_STEPS; ++k) {
            double ti = pl_int1(t_end - times[k], tau_0, gamma_d) - pl_int1(t_end - times[k + 1], tau_0, gamma_d);
            term_imp += f_rates[k] * (c_perm * dt + c_trans * ti);
        }

        double perm_cost = 0.0, trans_cost = 0.0;
        double self_i2 = pl_int2(dt, tau_0, gamma_d);
        for (int j = 0; j < N_STEPS; ++j) {
            double vj = rates[j];
            perm_cost += vj * f_rates[j] * (0.5 * dt * dt) * c_perm;
            trans_cost += vj * f_rates[j] * self_i2 * c_trans;
            double tj0 = times[j], tj1 = times[j + 1];
            for (int k = 0; k < j; ++k) {
                double fk = f_rates[k];
                perm_cost += vj * fk * (dt * dt) * c_perm;
                double it = pl_int2(tj1 - times[k], tau_0, gamma_d)
                          - pl_int2(tj1 - times[k + 1], tau_0, gamma_d)
                          - pl_int2(tj0 - times[k], tau_0, gamma_d)
                          + pl_int2(tj0 - times[k + 1], tau_0, gamma_d);
                trans_cost += vj * fk * it * c_trans;
            }
        }

        double rev_sum = 0.0;
        for (int r = 0; r < 5; ++r) {
            double t_eval = t_end + offsets[r];
            double imp = 0.0;
            for (int k = 0; k < N_STEPS; ++k) {
                double ti = pl_int1(t_eval - times[k], tau_0, gamma_d) - pl_int1(t_eval - times[k + 1], tau_0, gamma_d);
                imp += f_rates[k] * (c_perm * dt + c_trans * ti);
            }
            rev_sum += imp;
        }
        acc += (perm_cost + trans_cost) * 1e-5 + term_imp + rev_sum;
    }

    /* Part B: 100 Kissell-Glantz I-Star LM calibrations on 300 observations each */
    const int N_CAL = 100, N_OBS = 300;
    double ln_q[300], ln_s[300], ln_p[300], y[300];

    for (int c = 0; c < N_CAL; ++c) {
        double ta1 = 6500.0 + 20.0 * (double)c;
        double ta2 = 0.52 + 0.001 * (double)(c % 15);
        double ta3 = 0.94 + 0.005 * (double)(c % 10);
        double tb1 = 0.84 + 0.005 * (double)(c % 12);
        double ta4 = 0.45 + 0.01 * (double)(c % 10);

        for (int i = 0; i < N_OBS; ++i) {
            uint64_t seed = 500000ULL + (uint64_t)c * 1024ULL + (uint64_t)i * 3ULL;
            double q = 0.005 + 0.145 * det_u01(seed);
            double sig = 0.010 + 0.030 * det_u01(seed + 1);
            double pov = 0.03 + 0.32 * det_u01(seed + 2);
            double istar = ta1 * pow(q, ta2) * pow(sig, ta3);
            double true_bps = istar * (tb1 * pow(pov, ta4) + (1.0 - tb1));
            double noise = 0.25 * (det_u01(seed + 777) - 0.5);
            double obs = true_bps + noise;
            if (obs < 0.05) obs = 0.05;
            ln_q[i] = log(q); ln_s[i] = log(sig); ln_p[i] = log(pov); y[i] = obs;
        }

        double u[5] = { log(7500.0), log(0.50), log(1.00), log(0.88 / 0.12), log(0.50) };
        double damping = 1e-3;
        double cur_sse = 0.0;
        {
            double a1 = exp(u[0]), a2 = exp(u[1]), a3 = exp(u[2]), b1 = 1.0 / (1.0 + exp(-u[3])), a4 = exp(u[4]);
            for (int i = 0; i < N_OBS; ++i) {
                double pred = a1 * exp(a2 * ln_q[i] + a3 * ln_s[i]) * (b1 * exp(a4 * ln_p[i]) + (1.0 - b1));
                double r = pred - y[i];
                cur_sse += r * r;
            }
        }

        for (int iter = 0; iter < 40; ++iter) {
            double a1 = exp(clamp_d(u[0], -20.0, 20.0));
            double a2 = exp(clamp_d(u[1], -6.0, 3.0));
            double a3 = exp(clamp_d(u[2], -6.0, 3.0));
            double b1 = 1.0 / (1.0 + exp(-clamp_d(u[3], -12.0, 12.0)));
            double a4 = exp(clamp_d(u[4], -6.0, 3.0));

            double jtj[25] = {0}, jtr[5] = {0};
            for (int i = 0; i < N_OBS; ++i) {
                double istar = a1 * exp(a2 * ln_q[i] + a3 * ln_s[i]);
                double pp = exp(a4 * ln_p[i]);
                double pred = istar * (b1 * pp + (1.0 - b1));
                double r = pred - y[i];
                double jac[5] = {
                    pred,
                    pred * a2 * ln_q[i],
                    pred * a3 * ln_s[i],
                    istar * (pp - 1.0) * b1 * (1.0 - b1),
                    istar * b1 * pp * a4 * ln_p[i]
                };
                for (int ri = 0; ri < 5; ++ri) {
                    jtr[ri] += jac[ri] * r;
                    for (int ci = 0; ci < 5; ++ci) jtj[ri * 5 + ci] += jac[ri] * jac[ci];
                }
            }
            double ginf = 0.0;
            for (int k = 0; k < 5; ++k) if (fabs(jtr[k]) > ginf) ginf = fabs(jtr[k]);
            if (ginf < 1e-10) break;

            int accepted = 0, converged = 0;
            for (int tr = 0; tr < 12; ++tr) {
                double amat[25], rhs[5], step[5];
                memcpy(amat, jtj, sizeof(amat));
                for (int k = 0; k < 5; ++k) {
                    rhs[k] = -jtr[k];
                    double ds = amat[k * 5 + k];
                    if (ds < 1e-8) ds = 1e-8;
                    amat[k * 5 + k] += damping * ds;
                }
                if (solve_5x5(amat, rhs, step)) {
                    double uc[5], sn2 = 0.0;
                    for (int k = 0; k < 5; ++k) { uc[k] = u[k] + step[k]; sn2 += step[k] * step[k]; }
                    double ca1 = exp(clamp_d(uc[0], -20.0, 20.0));
                    double ca2 = exp(clamp_d(uc[1], -6.0, 3.0));
                    double ca3 = exp(clamp_d(uc[2], -6.0, 3.0));
                    double cb1 = 1.0 / (1.0 + exp(-clamp_d(uc[3], -12.0, 12.0)));
                    double ca4 = exp(clamp_d(uc[4], -6.0, 3.0));
                    double csse = 0.0;
                    for (int i = 0; i < N_OBS; ++i) {
                        double pred = ca1 * exp(ca2 * ln_q[i] + ca3 * ln_s[i]) * (cb1 * exp(ca4 * ln_p[i]) + (1.0 - cb1));
                        double r = pred - y[i];
                        csse += r * r;
                    }
                    if (csse < cur_sse) {
                        double rel = (cur_sse - csse) / (cur_sse + 1e-15);
                        memcpy(u, uc, sizeof(u));
                        cur_sse = csse;
                        damping *= 0.3;
                        if (damping < 1e-12) damping = 1e-12;
                        accepted = 1;
                        if (rel < 1e-12 || sqrt(sn2) < 1e-10) converged = 1;
                        break;
                    }
                }
                damping *= 5.0;
                if (damping > 1e12) damping = 1e12;
            }
            if (converged || !accepted) break;
        }

        double a1 = exp(clamp_d(u[0], -20.0, 20.0));
        double a2 = exp(clamp_d(u[1], -6.0, 3.0));
        double a3 = exp(clamp_d(u[2], -6.0, 3.0));
        double b1 = 1.0 / (1.0 + exp(-clamp_d(u[3], -12.0, 12.0)));
        double a4 = exp(clamp_d(u[4], -6.0, 3.0));
        double rmse = sqrt(cur_sse / (double)N_OBS);
        acc += a1 * 1e-3 + a2 + a3 + b1 + a4 + rmse;
    }

    return acc;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

static double median(double *vals, int n) {
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    memcpy(tmp, vals, (size_t)n * sizeof(double));
    qsort(tmp, (size_t)n, sizeof(double), cmp_double);
    double med = (n % 2 == 1) ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
    free(tmp);
    return med;
}

static void print_runs(const double *v, int n) {
    printf("[");
    for (int i = 0; i < n; ++i) {
        if (i > 0) printf(", ");
        printf("%.4f", v[i]);
    }
    printf("]");
}

int main(int argc, char **argv) {
    int iters = 9;
    if (argc >= 2) iters = atoi(argv[1]);
    if (iters < 1) iters = 7;

    /* Warmup */
    volatile double sink = workload_perold_blotter_tca()
                         + workload_almgren_chriss_frontier()
                         + workload_impact_gatheral_kissell();
    (void)sink;

    double *t1 = (double *)malloc((size_t)iters * sizeof(double));
    double *t2 = (double *)malloc((size_t)iters * sizeof(double));
    double *t3 = (double *)malloc((size_t)iters * sizeof(double));
    double c1 = 0.0, c2 = 0.0, c3 = 0.0;

    for (int i = 0; i < iters; ++i) {
        g_bench_salt = (uint64_t)i;
        double s = now_ms(); c1 = workload_perold_blotter_tca(); t1[i] = now_ms() - s;
    }
    for (int i = 0; i < iters; ++i) {
        g_bench_salt = (uint64_t)i;
        double s = now_ms(); c2 = workload_almgren_chriss_frontier(); t2[i] = now_ms() - s;
    }
    for (int i = 0; i < iters; ++i) {
        g_bench_salt = (uint64_t)i;
        double s = now_ms(); c3 = workload_impact_gatheral_kissell(); t3[i] = now_ms() - s;
    }

    printf("{\n");
    printf("  \"iterations\": %d,\n", iters);
    printf("  \"workloads\": {\n");
    printf("    \"perold_blotter_tca\": {\"median_ms\": %.4f, \"runs_ms\": ", median(t1, iters));
    print_runs(t1, iters);
    printf(", \"checksum\": %.12e},\n", c1);

    printf("    \"almgren_chriss_frontier\": {\"median_ms\": %.4f, \"runs_ms\": ", median(t2, iters));
    print_runs(t2, iters);
    printf(", \"checksum\": %.12e},\n", c2);

    printf("    \"impact_gatheral_kissell\": {\"median_ms\": %.4f, \"runs_ms\": ", median(t3, iters));
    print_runs(t3, iters);
    printf(", \"checksum\": %.12e}\n", c3);
    printf("  }\n");
    printf("}\n");

    free(t1); free(t2); free(t3);
    return 0;
}
