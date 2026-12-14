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
template <typename T>
void
mt_single_effect(const Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &lbf,
                 const T q,
                 const T pi0,
                 Eigen::Matrix<T, Eigen::Dynamic, 1> &log_bf,
                 Eigen::Matrix<T, Eigen::Dynamic, 1> &alpha,
                 Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic> &gamma)
{
    const Eigen::Index p = lbf.rows(), m = lbf.cols();
    const T c_q = mt_log_bf_const(q, m);
    const T logit_q = std::log(q) - std::log1p(-q);
    const T d_min = T(1e-4);

    log_bf.resize(p);
    alpha.resize(p);
    gamma.resize(p, m);
    if (p == 0) {
        return;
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
    alpha = (log_bf.array() + (log_pij - log_z)).exp().matrix();
}

#endif
