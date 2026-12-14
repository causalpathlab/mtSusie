#ifndef MTSUSIE_MT_BF_HH_
#define MTSUSIE_MT_BF_HH_

// Multi-trait single-effect step, in closed form.
//
// Effect model: I = 0 (no effect) with prior pi0, I = j with pi_j =
// (1 - pi0)/p. Given I = j, trait indicators zeta_t ~ iid Bernoulli(q),
// conditioned on at least one being 1; b_t ~ N(0, v0) where zeta_t = 1.
//
// From the per-trait log Bayes factors l[j,t], with x = l + logit(q),
// sp(x) = log(1 + e^x) and d_j = sum_t sp(x[j,t]):
//
//   log BF_j  = c_q + d_j + log(1 - e^{-d_j}),
//   c_q       = log((1-q)^m / (1 - (1-q)^m)),
//   gamma_jt  = sigmoid(x[j,t]) / (1 - e^{-d_j})   = P(zeta_t = 1 | I = j),
//   alpha_j   = pi_j BF_j / (pi0 + sum_k pi_k BF_k).
//
// When d_j underflows (every x[j,t] very negative), log(1 - e^{-d_j}) is
// replaced by log d_j = logsumexp_t log sp(x[j,t]), which keeps log BF_j
// finite and correctly ordered among null variables.

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>

// smallest gain in log marginal over no effect (a Bayes factor of about
// 1.001) that counts as an effect when choosing the prior variance
static constexpr double MT_MIN_LOG_GAIN = 1e-3;

// largest prior variance the empirical Bayes update may choose
static constexpr double MT_MAX_PRIOR_VAR = 1e4;

// softplus: log(1 + e^x), without overflow or loss of the tail
template <typename T>
inline T
mt_softplus(const T x)
{
    return std::max(x, T(0)) + std::log1p(std::exp(-std::abs(x)));
}

// log(1 - e^{-d}) for d > 0
template <typename T>
inline T
mt_log1mexp(const T d)
{
    static const T log2 = std::log(T(2));
    return (d > log2) ? std::log1p(-std::exp(-d)) : std::log(-std::expm1(-d));
}

// log ABF of b_hat with precision prec under N(0, v0) against no effect,
// 0.5 (b^2 prec k - log(1 + v0 prec)), k = v0 prec / (1 + v0 prec);
// 0 where prec = 0
template <typename T>
inline T
mt_wakefield_lbf(const T b, const T prec, const T v0)
{
    const T vp = v0 * prec;
    return T(0.5) * (b * b * prec * vp / (1 + vp) - std::log1p(vp));
}

// c_q = m log(1 - q) - log(1 - (1 - q)^m)
template <typename T>
inline T
mt_log_bf_const(const T q, const Eigen::Index m)
{
    const T mm = static_cast<T>(m);
    return mm * std::log1p(-q) - std::log(-std::expm1(mm * std::log1p(-q)));
}

// Empirical Bayes M-step for q under the prior conditioned on T != {}.
// gbar = sum alpha gamma / (m sum alpha), the expected fraction of traits
// affected per effect. Since E|T| = m q / (1 - (1-q)^m), the update solves
// f(q) = q / (1 - (1-q)^m) = gbar; f increases from 1/m (q -> 0) to 1 (q = 1),
// so bisection on (eps, 1 - eps) finds the root.
template <typename T>
T
mt_trait_prior_mstep(const T gbar, const Eigen::Index m, const T eps = T(1e-4))
{
    const T mm = static_cast<T>(m);
    auto f = [mm](const T q) { return q / -std::expm1(mm * std::log1p(-q)); };
    T lo = eps, hi = T(1) - eps;
    if (!(gbar > f(lo))) {
        return lo;
    }
    if (!(gbar < f(hi))) {
        return hi;
    }
    for (int it = 0; it < 60; ++it) {
        const T mid = T(0.5) * (lo + hi);
        if (f(mid) < gbar) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return T(0.5) * (lo + hi);
}

// Single-effect step for one effect.
// lbf:    p x m per-trait log Bayes factors
// q:      prior probability that a trait is affected (0 < q < 1)
// pi0:    prior probability of no effect (0 <= pi0 < 1)
// log_bf: p x 1 multi-trait log Bayes factors (output)
// alpha:  p x 1 posterior P(I = j) (output; sums to 1 - P(I = 0))
// gamma:  p x m posterior P(zeta_t = 1 | I = j) (output)
// Returns the log marginal against no effect, log(pi0 + sum_j pi_j BF_j).
// With want_post false, gamma and alpha are left unfinished.
template <typename T>
T
mt_single_effect(const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &lbf,
                 const T q,
                 const T pi0,
                 Eigen::Matrix<T, Eigen::Dynamic, 1> &log_bf,
                 Eigen::Matrix<T, Eigen::Dynamic, 1> &alpha,
                 Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &gamma,
                 const bool want_post = true)
{
    const Eigen::Index p = lbf.rows(), m = lbf.cols();
    const T c_q = mt_log_bf_const(q, m);
    const T logit_q = std::log(q) - std::log1p(-q);
    const T d_min = T(1e-4);

    log_bf.resize(p);
    alpha.resize(p);
    gamma.resize(p, m);
    if (p == 0) {
        return T(0);
    }

    for (Eigen::Index j = 0; j < p; ++j) {
        // gamma holds sp(x) until the last step
        T d = 0;
        for (Eigen::Index t = 0; t < m; ++t) {
            gamma(j, t) = mt_softplus(lbf(j, t) + logit_q);
            d += gamma(j, t);
        }

        // log(1 - e^{-d}), or log d = logsumexp_t log sp(x) where d underflows
        T log_norm;
        if (d >= d_min) {
            log_norm = mt_log1mexp(d);
            log_bf(j) = c_q + d + log_norm;
        } else {
            auto log_sp = [&](const Eigen::Index t) {
                const T x = lbf(j, t) + logit_q;
                return (x < T(-15)) ? x : std::log(gamma(j, t));
            };
            T mx = -std::numeric_limits<T>::infinity();
            for (Eigen::Index t = 0; t < m; ++t) {
                mx = std::max(mx, log_sp(t));
            }
            T s = 0;
            for (Eigen::Index t = 0; t < m; ++t) {
                s += std::exp(log_sp(t) - mx);
            }
            log_norm = mx + std::log(s);
            log_bf(j) = c_q + log_norm;
        }

        if (!want_post) {
            continue;
        }
        // log sigmoid(x) = x - sp(x)
        for (Eigen::Index t = 0; t < m; ++t) {
            const T x = lbf(j, t) + logit_q;
            gamma(j, t) = std::exp(x - gamma(j, t) - log_norm);
        }
    }

    // alpha_j = exp(log pi_j + log BF_j - Z),
    // Z = logsumexp(log pi0, {log pi_k + log BF_k})
    const T log_pi0 = std::log(pi0);
    const T log_pij = std::log1p(-pi0) - std::log(static_cast<T>(p));
    const T mx = std::max(log_pi0, log_pij + log_bf.maxCoeff());
    const T log_z = mx +
        std::log(std::exp(log_pi0 - mx) +
                 (log_bf.array() + (log_pij - mx)).exp().sum());
    if (want_post) {
        alpha = (log_bf.array() + (log_pij - log_z)).exp().matrix();
    }
    return log_z;
}

// Empirical Bayes prior variance of an effect: the v0 in (0, v_max] that
// maximizes the log marginal log(pi0 + sum_j pi_j BF_j(v0)), or 0 if no
// v0 beats no effect (log marginal 0) by MT_MIN_LOG_GAIN. b_hat and prec
// are p x m.
// A coarse grid on log v0 brackets the peak; golden section refines it.
template <typename T>
T
mt_optimize_prior_var(
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &b_hat,
    const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &prec,
    const T q,
    const T pi0,
    const T v_max)
{
    using MatT = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
    using VecT = Eigen::Matrix<T, Eigen::Dynamic, 1>;

    const T prec_max = (prec.size() > 0) ? prec.maxCoeff() : T(0);
    if (!(prec_max > 0) || !(v_max > 0)) {
        return T(0);
    }

    MatT lbf(b_hat.rows(), b_hat.cols()), gamma;
    VecT log_bf, alpha;
    auto log_marginal = [&](const T u) {
        const T v0 = std::exp(u);
        lbf = b_hat.binaryExpr(prec, [v0](const T b, const T pr) {
            return mt_wakefield_lbf(b, pr, v0);
        });
        return mt_single_effect(lbf, q, pi0, log_bf, alpha, gamma, false);
    };

    // from well below the sampling variance 1/prec_max up to v_max
    const T u_lo = std::min(std::log(T(1e-6) / prec_max), std::log(v_max));
    const T u_hi = std::log(v_max);
    const int n_grid = 13;
    const T du = (u_hi - u_lo) / (n_grid - 1);
    int k_best = 0;
    T f_best = -std::numeric_limits<T>::infinity();
    for (int k = 0; k < n_grid; ++k) {
        const T f = log_marginal(u_lo + du * k);
        if (f > f_best) {
            f_best = f;
            k_best = k;
        }
    }

    // golden section on the grid cells next to the best point
    T a = u_lo + du * std::max(k_best - 1, 0);
    T b = u_lo + du * std::min(k_best + 1, n_grid - 1);
    T u_best = u_lo + du * k_best;
    const T r = T(0.6180339887498949);
    T c = b - r * (b - a), d = a + r * (b - a);
    T fc = log_marginal(c), fd = log_marginal(d);
    for (int it = 0; it < 25; ++it) {
        if (fc > fd) {
            b = d;
            d = c;
            fd = fc;
            c = b - r * (b - a);
            fc = log_marginal(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + r * (b - a);
            fd = log_marginal(d);
        }
    }
    if (fc > f_best) {
        f_best = fc;
        u_best = c;
    }
    if (fd > f_best) {
        f_best = fd;
        u_best = d;
    }
    return (f_best > T(MT_MIN_LOG_GAIN)) ? std::exp(u_best) : T(0);
}

#endif
