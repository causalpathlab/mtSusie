#ifndef MTSUSIE_SINGLE_EFFECT_HH_
#define MTSUSIE_SINGLE_EFFECT_HH_

// One multi-trait single effect, fitted to the partial residuals R (n x m)
// of the other effects:
//
//   1. least squares per variable and trait: b_hat[j,t], s2[j,t]
//   2. per-trait log Bayes factors l[j,t] (Wakefield ABF)
//
// X must be finite (see finite_or_zero); R may hold non-finite entries,
// which count as zero.
//   3. multi-trait selection: alpha[j], gamma[j,t] (mtSusie_mt_bf.hh)
//   4. posterior of an included effect: mu[j,t], var[j,t]
//
// The posterior mean of the effect on trait t is
// sum_j alpha[j] gamma[j,t] mu[j,t] X[,j].

struct shared_effect_stat_t {

    using ColVec = typename Eigen::internal::plain_col_type<Mat>::type;

    explicit shared_effect_stat_t(const Index num_variable,
                                  const Index num_output)
        : p(num_variable)
        , m(num_output)
        , v0(1)
        , q(.5)
        , pi0(.5)
        , x2_p(ColVec::Zero(p))
        , mle_mean_pm(Mat::Zero(p, m))
        , prec_pm(Mat::Zero(p, m))
        , lbf_pm(Mat::Zero(p, m))
        , alpha_p(ColVec::Zero(p))
        , gamma_pm(Mat::Zero(p, m))
        , post_mean_pm(Mat::Zero(p, m))
        , post_var_pm(Mat::Zero(p, m))
    {
    }

    const Index p, m;

    // prior, set by the caller for each effect
    Scalar v0;  // variance of an included effect
    Scalar q;   // probability that a trait is affected
    Scalar pi0; // probability of no effect

    // least squares on the partial residuals
    ColVec x2_p;     // sum_i x[i,j]^2
    Mat mle_mean_pm; // b_hat[j,t]
    Mat prec_pm;     // 1 / s2[j,t] = x2[j] / sigma2[t]; 0 if uninformative
    Mat lbf_pm;      // per-trait log Bayes factor

    // posterior
    ColVec alpha_p;   // P(I = j); sums to 1 - P(no effect)
    Mat gamma_pm;     // P(trait t affected | I = j)
    Mat post_mean_pm; // E[b | I = j, trait t affected]
    Mat post_var_pm;  // V[b | I = j, trait t affected]
    Mat fitted_nm;    // X E[b], n x m
};

// Least squares in precision form: prec = 1/s2 = x2[j] / sigma2[t].
// Degenerate inputs carry no information and get prec = 0, b_hat = 0: a
// column whose x2 is 0 or overflows, or a trait whose sigma2 is not positive.
// Every later step is then well defined without further checks.
template <typename Derived1, typename Derived2, typename Derived3>
void
update_mle_stat(shared_effect_stat_t &stat,
                const Eigen::MatrixBase<Derived1> &X,
                const Eigen::MatrixBase<Derived2> &R,
                const Eigen::MatrixBase<Derived3> &residvar_m)
{
    inf_zero_op<Mat> op;
    stat.x2_p = X.colwise().squaredNorm().transpose();
    stat.x2_p = (stat.x2_p.array().isFinite()).select(stat.x2_p, 0);

    // the one guard: prec must be finite and >= 0, else 0
    const Mat inv_sigma2_m = residvar_m.derived().array().inverse().matrix();
    stat.prec_pm.noalias() = stat.x2_p * inv_sigma2_m;
    stat.prec_pm =
        (stat.prec_pm.array().isFinite() && stat.prec_pm.array() >= 0)
            .select(stat.prec_pm, 0);

    // b_hat[j,t] = sum_i x[i,j] r[i,t] / x2[j]
    stat.mle_mean_pm.noalias() = X.transpose() * R.unaryExpr(op);
    stat.mle_mean_pm =
        (stat.prec_pm.array() > 0)
            .select(stat.mle_mean_pm.array().colwise() / stat.x2_p.array(), 0)
            .matrix();
}

// log ABF of N(0, v0) against no effect, with k = v0 prec / (1 + v0 prec):
// 0.5 * (b^2 prec k - log(1 + v0 prec)); 0 where prec = 0
inline void
calibrate_lbf(shared_effect_stat_t &stat)
{
    const Scalar v0 = stat.v0;
    stat.lbf_pm =
        stat.mle_mean_pm.binaryExpr(stat.prec_pm,
                                    [v0](const Scalar b,
                                         const Scalar prec) -> Scalar {
                                        const Scalar vp = v0 * prec;
                                        return 0.5 *
                                            (b * b * prec * vp / (1 + vp) -
                                             std::log1p(vp));
                                    });
}

inline void
calibrate_post_selection(shared_effect_stat_t &stat)
{
    shared_effect_stat_t::ColVec log_bf_p;
    mt_single_effect(stat.lbf_pm,
                     stat.q,
                     stat.pi0,
                     log_bf_p,
                     stat.alpha_p,
                     stat.gamma_pm);
}

// mu = b_hat v0 prec / (1 + v0 prec),  var = v0 / (1 + v0 prec);
// prec = 0 gives the prior (0, v0)
inline void
calibrate_post_stat(shared_effect_stat_t &stat)
{
    const auto vp = stat.v0 * stat.prec_pm.array();
    stat.post_var_pm = (stat.v0 / (1 + vp)).matrix();
    stat.post_mean_pm = (stat.mle_mean_pm.array() * vp / (1 + vp)).matrix();
}

// weight alpha[j] gamma[j,t] of each variable and trait
inline Mat
inclusion_weight(const shared_effect_stat_t &stat)
{
    return stat.gamma_pm.array().colwise() * stat.alpha_p.array();
}

// E[b^2 | included] = sum alpha gamma (mu^2 + var) / sum alpha gamma
inline void
calibrate_prior_var(shared_effect_stat_t &stat,
                    const Scalar max_var = 10000.,
                    const Scalar update_rate = .1)
{
    const Mat w_pm = inclusion_weight(stat);
    const Scalar denom = sum_safe(w_pm);
    if (!(denom > 0)) {
        return;
    }
    const Scalar new_v0 =
        sum_safe(w_pm.cwiseProduct(
            stat.post_mean_pm.cwiseProduct(stat.post_mean_pm) +
            stat.post_var_pm)) /
        denom;

    const Scalar v0 = stat.v0 * (1 - update_rate) + new_v0 * update_rate;
    stat.v0 = std::min(v0, max_var);
}

// Expected log-likelihood of the partial residuals R under this effect.
// Also stores the fitted values X E[b] in stat.fitted_nm.
//
// Only one variable carries the effect, so per trait
// E||r - X b||^2 = ||r - X E[b]||^2 + sum_j x2[j] E[b_j^2] - ||X E[b]||^2.
template <typename Derived1, typename Derived2, typename Derived3>
Scalar
calculate_posterior_loglik(shared_effect_stat_t &stat,
                           const Eigen::MatrixBase<Derived1> &X,
                           const Eigen::MatrixBase<Derived2> &R,
                           const Eigen::MatrixBase<Derived3> &residvar_m)
{
    const Scalar n = X.rows();
    const Scalar eps = 1e-8;

    const Mat w_pm = inclusion_weight(stat);
    const Mat eb_pm = w_pm.cwiseProduct(stat.post_mean_pm);
    const Mat eb2_pm = w_pm.cwiseProduct(
        stat.post_mean_pm.cwiseProduct(stat.post_mean_pm) + stat.post_var_pm);

    stat.fitted_nm.noalias() = X * eb_pm;

    Scalar llik = 0;
    for (Index t = 0; t < R.cols(); ++t) {
        // non-finite residuals (missing values) count as zero
        const Scalar rss = sum_safe(
            (R.col(t) - stat.fitted_nm.col(t)).array().square().matrix());
        const Scalar evar =
            stat.x2_p.dot(eb2_pm.col(t)) - stat.fitted_nm.col(t).squaredNorm();
        llik -= 0.5 * (rss + evar) / (residvar_m(t) + eps);
        llik -= 0.5 * n * std::log(residvar_m(t) * 2. * M_PI + eps);
    }
    return llik;
}

// Fit one single effect to the partial residuals R, with prior variance v0.
// Returns the expected log-likelihood; leaves the posterior and the fitted
// values in stat.
template <typename Derived1, typename Derived2, typename Derived3>
Scalar
SER(const Eigen::MatrixBase<Derived1> &X,
    const Eigen::MatrixBase<Derived2> &R,
    const Eigen::MatrixBase<Derived3> &residvar_m,
    const Scalar v0,
    shared_effect_stat_t &stat,
    const bool do_calibrate_prior = false)
{
    stat.v0 = v0;
    update_mle_stat(stat, X, R, residvar_m);
    calibrate_lbf(stat);
    calibrate_post_selection(stat);
    calibrate_post_stat(stat);
    if (do_calibrate_prior) {
        calibrate_prior_var(stat);
    }
    return calculate_posterior_loglik(stat, X, R, residvar_m);
}

#endif
