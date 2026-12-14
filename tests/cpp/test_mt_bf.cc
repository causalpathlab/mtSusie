// Unit tests for the multi-trait single-effect step (mtSusie_mt_bf.hh).
// Build and run: make test-cpp

#include <Eigen/Dense>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "../../src/mtSusie_mt_bf.hh"

using MatF = Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic>;
using VecF = Eigen::Matrix<float, Eigen::Dynamic, 1>;

static int n_fail = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            ++n_fail;                                                 \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            std::fprintf(stderr, __VA_ARGS__);                        \
            std::fprintf(stderr, "\n");                               \
        }                                                             \
    } while (0)

static bool
close(double a, double b, double rtol, double atol = 1e-6)
{
    return std::abs(a - b) <= atol + rtol * std::abs(b);
}

// Brute force over the 2^m - 1 non-empty trait sets, in double:
// BF = sum_T q^|T| (1-q)^(m-|T|) / (1 - (1-q)^m) prod_{t in T} ABF_t
// gamma_t = sum_{T ni t} w_T prod ABF / BF
static void
brute_force(const std::vector<double> &lbf,
            const double q,
            double &bf,
            std::vector<double> &gamma)
{
    const int m = static_cast<int>(lbf.size());
    const double norm = 1. - std::pow(1. - q, m);
    bf = 0;
    gamma.assign(m, 0.);
    for (int mask = 1; mask < (1 << m); ++mask) {
        double w = 1. / norm;
        double lik = 1.;
        for (int t = 0; t < m; ++t) {
            if (mask & (1 << t)) {
                w *= q;
                lik *= std::exp(lbf[t]);
            } else {
                w *= 1. - q;
            }
        }
        bf += w * lik;
        for (int t = 0; t < m; ++t) {
            if (mask & (1 << t))
                gamma[t] += w * lik;
        }
    }
    for (int t = 0; t < m; ++t)
        gamma[t] /= bf;
}

// (1) closed form equals enumeration, for random small m
static void
test_enumeration()
{
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> unif_l(-6., 6.);
    std::uniform_real_distribution<double> unif_q(0.05, 0.95);
    std::uniform_int_distribution<int> unif_m(1, 6);

    for (int rep = 0; rep < 200; ++rep) {
        const int m = unif_m(rng);
        const int p = 3;
        const double q = unif_q(rng);
        MatF lbf(p, m);
        for (int j = 0; j < p; ++j)
            for (int t = 0; t < m; ++t)
                lbf(j, t) = static_cast<float>(unif_l(rng));

        VecF log_bf(p), alpha(p);
        MatF gamma(p, m);
        mt_single_effect(lbf, static_cast<float>(q), 0.f, log_bf, alpha, gamma);

        for (int j = 0; j < p; ++j) {
            std::vector<double> l(m), g;
            for (int t = 0; t < m; ++t)
                l[t] = lbf(j, t);
            double bf;
            brute_force(l, q, bf, g);
            CHECK(close(log_bf(j), std::log(bf), 1e-4, 1e-4),
                  "log BF m=%d q=%.3f: %g vs %g",
                  m,
                  q,
                  log_bf(j),
                  std::log(bf));
            for (int t = 0; t < m; ++t) {
                CHECK(close(gamma(j, t), g[t], 1e-4, 1e-5),
                      "gamma m=%d t=%d: %g vs %g",
                      m,
                      t,
                      gamma(j, t),
                      g[t]);
            }
        }
    }
}

// (2) m = 1 reduces to single-trait SER with a null weight
static void
test_single_trait()
{
    const int p = 5;
    const float pi0 = 0.3f;
    MatF lbf(p, 1);
    lbf << -1.f, 0.f, 2.f, 5.f, -3.f;
    for (float q : { 0.1f, 0.5f, 0.9f }) {
        VecF log_bf(p), alpha(p);
        MatF gamma(p, 1);
        mt_single_effect(lbf, q, pi0, log_bf, alpha, gamma);

        double denom = pi0;
        for (int j = 0; j < p; ++j)
            denom += (1. - pi0) / p * std::exp(lbf(j, 0));
        for (int j = 0; j < p; ++j) {
            CHECK(close(log_bf(j), lbf(j, 0), 1e-5, 1e-5),
                  "m=1 log BF %g vs %g",
                  log_bf(j),
                  lbf(j, 0));
            CHECK(close(gamma(j, 0), 1., 1e-5), "m=1 gamma %g", gamma(j, 0));
            const double a = (1. - pi0) / p * std::exp(lbf(j, 0)) / denom;
            CHECK(close(alpha(j), a, 1e-5, 1e-7),
                  "m=1 alpha %g vs %g",
                  alpha(j),
                  a);
        }
    }
}

// (3) single-precision stability at the extremes
static void
test_extremes()
{
    const int m = 4;
    const float q = 0.5f;
    const float cq = mt_log_bf_const(q, m);

    // all very negative: finite, = c_q + logsumexp(x), correctly ordered
    {
        MatF lbf(3, m);
        lbf.row(0).setConstant(-200.f);
        lbf.row(1).setConstant(-201.f);
        lbf.row(2) << -200.f, -300.f, -300.f, -300.f;
        VecF log_bf(3), alpha(3);
        MatF gamma(3, m);
        mt_single_effect(lbf, q, 0.5f, log_bf, alpha, gamma);

        const double x0 = -200. + std::log(q / (1. - q));
        const double expect0 = cq + x0 + std::log(static_cast<double>(m));
        CHECK(std::isfinite(log_bf(0)), "log BF not finite: %g", log_bf(0));
        CHECK(close(log_bf(0), expect0, 1e-5), "%g vs %g", log_bf(0), expect0);
        CHECK(log_bf(0) > log_bf(1), "ordering %g %g", log_bf(0), log_bf(1));
        CHECK(log_bf(0) > log_bf(2), "ordering %g %g", log_bf(0), log_bf(2));
        CHECK(close(log_bf(2), cq + x0, 1e-5), "%g vs %g", log_bf(2), cq + x0);
        for (int j = 0; j < 3; ++j) {
            CHECK(std::isfinite(alpha(j)) && alpha(j) >= 0.f,
                  "alpha %g",
                  alpha(j));
            for (int t = 0; t < m; ++t)
                CHECK(std::isfinite(gamma(j, t)) && gamma(j, t) >= 0.f &&
                          gamma(j, t) <= 1.f + 1e-5f,
                      "gamma %g",
                      gamma(j, t));
        }
        // given an effect, it sits on one trait equally likely
        CHECK(close(gamma(0, 0), 1. / m, 1e-4), "gamma %g", gamma(0, 0));
        CHECK(close(gamma(2, 0), 1., 1e-4), "gamma %g", gamma(2, 0));
    }

    // all very positive: no overflow
    {
        MatF lbf(2, m);
        lbf.row(0).setConstant(200.f);
        lbf.row(1).setConstant(199.f);
        VecF log_bf(2), alpha(2);
        MatF gamma(2, m);
        mt_single_effect(lbf, q, 0.5f, log_bf, alpha, gamma);
        const double expect = cq + m * 200.;
        CHECK(std::isfinite(log_bf(0)), "log BF %g", log_bf(0));
        CHECK(close(log_bf(0), expect, 1e-5), "%g vs %g", log_bf(0), expect);
        CHECK(log_bf(0) > log_bf(1), "ordering");
        CHECK(close(alpha(0) + alpha(1), 1., 1e-4), "alpha sum");
        CHECK(alpha(0) > alpha(1), "alpha order");
        for (int t = 0; t < m; ++t)
            CHECK(close(gamma(0, t), 1., 1e-5), "gamma %g", gamma(0, t));
    }
}

// (4) a variable with no effect on any trait: BF -> 0.
// Without the conditioning on T != {} the BF stays >= (1-q)^m.
static void
test_null_bf_vanishes()
{
    const int m = 3;
    for (float q : { 0.1f, 0.5f, 0.9f }) {
        MatF lbf(1, m);
        lbf.setConstant(-30.f);
        VecF log_bf(1), alpha(1);
        MatF gamma(1, m);
        mt_single_effect(lbf, q, 0.5f, log_bf, alpha, gamma);
        CHECK(log_bf(0) < -20.f, "null log BF %g should be << 0", log_bf(0));
        CHECK(alpha(0) < 1e-8f, "null alpha %g should vanish", alpha(0));
    }
}

// null weight enters the denominator: alpha need not sum to one
static void
test_null_weight()
{
    MatF lbf(4, 2);
    lbf.setZero();
    VecF log_bf(4), alpha(4);
    MatF gamma(4, 2);
    mt_single_effect(lbf, 0.5f, 0.2f, log_bf, alpha, gamma);
    // all BF = 1 (ABF = 1 everywhere) => alpha_j = pi_j = 0.8 / 4
    for (int j = 0; j < 4; ++j)
        CHECK(close(alpha(j), 0.2, 1e-5), "alpha %g", alpha(j));
    CHECK(close(alpha.sum(), 0.8, 1e-5), "alpha sum %g", alpha.sum());
}

// Empirical Bayes q under the prior conditioned on T != {}:
// the M-step solves q / (1 - (1-q)^m) = gbar, with gbar = E|T| / m.
static void
test_trait_prior_mstep()
{
    for (int m : { 2, 3, 5, 10 }) {
        for (double q0 : { 0.05, 0.2, 0.5, 0.8, 0.95 }) {
            // exact expectation of |T|/m under the conditioned prior
            const double gbar = q0 / (1. - std::pow(1. - q0, m));
            const float q = mt_trait_prior_mstep(static_cast<float>(gbar), m);
            CHECK(close(q, q0, 1e-3, 1e-4), "m=%d q0=%g: q=%g", m, q0, q);
        }
    }

    // large sample from the conditioned prior (rejection sampling)
    {
        std::mt19937 rng(7);
        const int m = 4;
        const double q0 = 0.3;
        std::bernoulli_distribution coin(q0);
        long n_eff = 0, n_on = 0;
        while (n_eff < 200000) {
            int k = 0;
            for (int t = 0; t < m; ++t)
                k += coin(rng);
            if (k == 0)
                continue;
            ++n_eff;
            n_on += k;
        }
        const double gbar = static_cast<double>(n_on) / (m * n_eff);
        const float q = mt_trait_prior_mstep(static_cast<float>(gbar), m);
        CHECK(close(q, q0, 2e-2), "sampled: q=%g vs %g", q, q0);
    }

    // boundaries: gbar at 1/m and at 1 stay inside (0, 1)
    {
        const float lo = mt_trait_prior_mstep(0.25f, 4);
        const float hi = mt_trait_prior_mstep(1.f, 4);
        CHECK(lo > 0.f && lo < 1e-3f, "lo %g", lo);
        CHECK(hi < 1.f && hi > 1.f - 1e-3f, "hi %g", hi);
    }
}

// pi0 = 0: classic SuSiE, alpha sums to one
static void
test_zero_null_weight()
{
    MatF lbf(3, 2);
    lbf << 1.f, 0.f, -2.f, 3.f, 0.f, 0.f;
    VecF log_bf(3), alpha(3);
    MatF gamma(3, 2);
    mt_single_effect(lbf, 0.5f, 0.f, log_bf, alpha, gamma);
    CHECK(close(alpha.sum(), 1., 1e-5), "alpha sum %g", alpha.sum());
    const double z = std::exp(log_bf(0)) + std::exp(log_bf(1)) +
        std::exp(log_bf(2));
    CHECK(close(alpha(0), std::exp(log_bf(0)) / z, 1e-5),
          "alpha %g",
          alpha(0));
}

// no variables: empty outputs, no read past the end
static void
test_no_variables()
{
    MatF lbf(0, 3);
    VecF log_bf, alpha;
    MatF gamma;
    mt_single_effect(lbf, 0.5f, 0.5f, log_bf, alpha, gamma);
    CHECK(log_bf.size() == 0 && alpha.size() == 0 && gamma.rows() == 0,
          "sizes %ld %ld %ld",
          static_cast<long>(log_bf.size()),
          static_cast<long>(alpha.size()),
          static_cast<long>(gamma.rows()));
}

// log marginal of the effect against no effect, log(pi0 + sum pi_j BF_j),
// as a function of v0, in double; ABF per trait
static double
log_marginal_ref(const MatF &b,
                 const MatF &prec,
                 double q,
                 double pi0,
                 double v0)
{
    const int p = static_cast<int>(b.rows()), m = static_cast<int>(b.cols());
    double z = pi0;
    for (int j = 0; j < p; ++j) {
        std::vector<double> l(m), g;
        for (int t = 0; t < m; ++t) {
            const double vp = v0 * prec(j, t);
            l[t] = 0.5 *
                (double(b(j, t)) * b(j, t) * prec(j, t) * vp / (1 + vp) -
                 std::log1p(vp));
        }
        double bf;
        brute_force(l, q, bf, g);
        z += (1. - pi0) / p * bf;
    }
    return std::log(z);
}

// mt_single_effect returns log(pi0 + sum pi_j BF_j); 0 when every lbf is 0
static void
test_log_marginal()
{
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int p = 6, m = 4;
    MatF b(p, m), prec = MatF::Constant(p, m, 3.f);
    for (int j = 0; j < p; ++j)
        for (int t = 0; t < m; ++t)
            b(j, t) = nd(rng);
    for (double pi0 : { 0., 0.3 }) {
        MatF lbf(p, m);
        for (int j = 0; j < p; ++j)
            for (int t = 0; t < m; ++t)
                lbf(j, t) = mt_wakefield_lbf(b(j, t), prec(j, t), 0.7f);
        VecF log_bf, alpha;
        MatF gamma;
        const float lz =
            mt_single_effect(lbf, 0.3f, float(pi0), log_bf, alpha, gamma);
        const double ref = log_marginal_ref(b, prec, 0.3, pi0, 0.7);
        CHECK(close(lz, ref, 1e-4, 1e-5), "log_z %g vs %g", lz, ref);

        const float lz0 = mt_single_effect(MatF::Zero(p, m).eval(),
                                           0.3f,
                                           float(pi0),
                                           log_bf,
                                           alpha,
                                           gamma);
        CHECK(std::abs(lz0) < 1e-5, "log_z at lbf = 0: %g", lz0);
    }
}

// one variable, one trait, no null weight: the marginal is the ABF, which
// peaks at v0 = b^2 - 1/prec, and at v0 = 0 when b^2 <= 1/prec
static void
test_prior_var_single()
{
    const MatF prec = MatF::Constant(1, 1, 4.f);
    const float v_big = mt_optimize_prior_var(MatF(MatF::Constant(1, 1, 2.f)),
                                              prec,
                                              0.5f,
                                              0.f,
                                              1e4f);
    // float locates a flat peak only to about sqrt(eps) in log v0
    CHECK(close(v_big, 3.75, 1e-2), "v0 %g, want 3.75", v_big);
    const float v_small = mt_optimize_prior_var(MatF(MatF::Constant(1, 1, .3f)),
                                                prec,
                                                0.5f,
                                                0.f,
                                                1e4f);
    CHECK(v_small == 0.f, "v0 %g, want 0", v_small);
}

// no signal: every v0 > 0 lowers the marginal, so v0 = 0 exactly
static void
test_prior_var_null()
{
    const MatF b = MatF::Zero(20, 3), prec = MatF::Constant(20, 3, 50.f);
    for (float pi0 : { 0.f, 0.5f }) {
        const float v0 = mt_optimize_prior_var(b, prec, 0.3f, pi0, 1e4f);
        CHECK(v0 == 0.f, "pi0 %g: v0 %g, want 0", pi0, v0);
    }
}

// signal on some traits: the chosen v0 is at least as good as the best
// point of a fine grid, and better than no effect
static void
test_prior_var_grid()
{
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int p = 40, m = 5;
    MatF b(p, m), prec(p, m);
    for (int j = 0; j < p; ++j)
        for (int t = 0; t < m; ++t) {
            prec(j, t) = 100.f;
            b(j, t) = nd(rng) * 0.1f;
        }
    for (int t = 0; t < 3; ++t)
        b(5, t) += 0.4f;
    for (float pi0 : { 0.f, 0.5f }) {
        const float v0 = mt_optimize_prior_var(b, prec, 0.3f, pi0, 1e4f);
        const double at = log_marginal_ref(b, prec, 0.3, pi0, v0);
        double best = 0;
        for (double u = -12; u <= 9; u += 0.01)
            best = std::max(best,
                            log_marginal_ref(b, prec, 0.3, pi0, std::exp(u)));
        CHECK(v0 > 0 && at >= best - 1e-3,
              "pi0 %g: v0 %g gives %g, grid best %g",
              pi0,
              v0,
              at,
              best);
    }
}

// noise only: a positive v0 must beat no effect by the documented margin,
// never by float rounding at the bottom of the search range
static void
test_prior_var_noise()
{
    std::mt19937 rng(3);
    std::normal_distribution<float> nd(0.f, 1.f);
    const int p = 200, m = 3;
    const float prec = 100.f;
    int n_bad = 0;
    for (int rep = 0; rep < 100; ++rep) {
        MatF b(p, m);
        for (int j = 0; j < p; ++j)
            for (int t = 0; t < m; ++t)
                b(j, t) = nd(rng) / std::sqrt(prec);
        const MatF pr = MatF::Constant(p, m, prec);
        const float v0 = mt_optimize_prior_var(b, pr, 0.3f, 0.5f, 1e4f);
        if (v0 > 0 &&
            log_marginal_ref(b, pr, 0.3, 0.5, v0) < 0.5 * MT_MIN_LOG_GAIN)
            ++n_bad;
    }
    CHECK(n_bad == 0, "%d noise fits kept v0 > 0 without a real gain", n_bad);
}

int
main()
{
    test_enumeration();
    test_single_trait();
    test_extremes();
    test_null_bf_vanishes();
    test_null_weight();
    test_trait_prior_mstep();
    test_zero_null_weight();
    test_no_variables();
    test_log_marginal();
    test_prior_var_single();
    test_prior_var_null();
    test_prior_var_grid();
    test_prior_var_noise();
    if (n_fail > 0) {
        std::fprintf(stderr, "%d check(s) failed\n", n_fail);
        return 1;
    }
    std::printf("all tests passed\n");
    return 0;
}
