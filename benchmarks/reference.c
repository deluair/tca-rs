// C99 kernels. Column buffers and result storage are supplied by check.py.
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <time.h>
#include <pthread.h>
#include <stdlib.h>

static double elapsed(struct timespec start) {
    struct timespec end;
    clock_gettime(CLOCK_MONOTONIC, &end);
    return 1e3 * (end.tv_sec - start.tv_sec) + 1e-6 * (end.tv_nsec - start.tv_nsec);
}

enum { THREADS = 8 };
typedef struct {
    size_t lo, hi, n;
    const uint64_t *t;
    const double *p, *q;
    double partial[9];
} Job;

static void run(Job *jobs, size_t n, const uint64_t *t, const double *p,
                const double *q, void *(*kernel)(void *)) {
    pthread_t ids[THREADS-1];
    for (size_t k = 0; k < THREADS; k++) {
        jobs[k] = (Job){k*n/THREADS, (k+1)*n/THREADS, n, t, p, q, {0}};
        if (k+1 == THREADS) kernel(&jobs[k]);
        else if (pthread_create(&ids[k], NULL, kernel, &jobs[k])) abort();
    }
    for (size_t k = 0; k < THREADS-1; k++) {
        if (pthread_join(ids[k], NULL)) abort();
    }
}

static void *mark_range(void *arg) {
    Job *job = arg;
    const uint64_t *t = job->t;
    const double *p = job->p, *q = job->q;
    size_t n = job->n;
    const uint64_t horizon[] = {1000, 10000, 60000};
    for (size_t h = 0; h < 3; h++) {
        double qty = 0, sum = 0;
        size_t j = job->lo, hi = n;
        while (j+1 < hi) {
            size_t mid = (j+hi)/2;
            if (t[mid] <= t[job->lo]+horizon[h]) j = mid;
            else hi = mid;
        }
        for (size_t i = job->lo; i < job->hi && t[i] <= t[n-1] - horizon[h]; i++) {
            while (j+1 < n && t[j+1] <= t[i] + horizon[h]) ++j;
            sum += q[i] * (p[j] - p[i]) / p[i];
            qty += fabs(q[i]);
        }
        job->partial[2*h] = sum;
        job->partial[2*h+1] = qty;
    }
    return NULL;
}

double markout(size_t n, const uint64_t *t, const double *p,
               const double *q, double *out) {
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    Job jobs[THREADS];
    run(jobs, n, t, p, q, mark_range);
    for (size_t h = 0; h < 3; h++) {
        double sum = 0, qty = 0;
        for (size_t k = 0; k < THREADS; k++) {
            sum += jobs[k].partial[2*h];
            qty += jobs[k].partial[2*h+1];
        }
        out[h] = 10000 * sum / qty;
    }
    return elapsed(start);
}

double pressure(size_t n, const uint64_t *restrict t, const double *restrict q,
                double *restrict out) {
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    const double rate = -log(2.0) / 10000.0;
    double z = 0, ss = 0;
    uint64_t last = t[0];
    for (size_t i = 0; i < n; i++) {
        z = z * exp(rate * (t[i] - last)) + copysign(sqrt(fabs(q[i])), q[i]);
        ss += z*z;
        last = t[i];
    }
    out[0] = z;
    out[1] = sqrt(ss / n);
    return elapsed(start);
}

static void *frontier_range(void *arg) {
    Job *job = arg;
    const double *variance = job->p + job->lo;
    size_t n = job->hi - job->lo;
    double *out = job->partial;
    enum { BLOCK = 256 };
    const double scale[] = {1, 10, 100};
    for (size_t s = 0; s < 3; s++) {
        double peak = 0, cost = 0, risk = 0;
        for (size_t base = 0; base < n; base += BLOCK) {
            double u[BLOCK], b[BLOCK], c[BLOCK], r[BLOCK];
            const size_t m = n-base < BLOCK ? n-base : BLOCK;
            for (size_t i = 0; i < m; i++) {
                u[i] = variance[base+i] * scale[s];
                b[i] = c[i] = 1;
                r[i] = 0;
            }
            for (int k = 1; k < 32; k++) {
                for (size_t i = 0; i < m; i++) {
                    double a = b[i] + u[i], x = 1 / (1+a);
                    b[i] = a * x;
                    c[i] = b[i]*b[i] + x*x*c[i];
                    r[i] = x*x*(1+r[i]);
                }
            }
            for (size_t i = 0; i < m; i++) {
                peak += b[i];
                cost += c[i];
                risk += r[i];
            }
        }
        out[3*s] = peak;
        out[3*s+1] = cost;
        out[3*s+2] = risk;
    }
    return NULL;
}

double frontier(size_t n, const double *variance, double *out) {
    struct timespec start;
    clock_gettime(CLOCK_MONOTONIC, &start);
    Job jobs[THREADS];
    run(jobs, n, NULL, variance, NULL, frontier_range);
    for (size_t j = 0; j < 9; j++) {
        double sum = 0;
        for (size_t k = 0; k < THREADS; k++) sum += jobs[k].partial[j];
        out[j] = sum / n;
    }
    return elapsed(start);
}
