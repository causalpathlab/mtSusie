#ifndef MTSUSIE_REGRESSION_HH_
#define MTSUSIE_REGRESSION_HH_

// Posterior of one fitted single effect (level l)
struct effect_level_t {
    effect_level_t(const Index n, const Index p, const Index m)
        : mean(Mat::Zero(p, m))
        , var(Mat::Ones(p, m))
        , z(Mat::Zero(p, m))
        , lbf(Mat::Zero(p, m))
        , gamma(Mat::Zero(p, m))
        , fitted(Mat::Zero(n, m))
    {
    }

    Mat mean;   // p x m, E[b | I = j, trait t affected]
    Mat var;    // p x m, V[b | I = j, trait t affected]
    Mat z;      // p x m, z-scores on the partial residuals
    Mat lbf;    // p x m, per-trait log Bayes factors
    Mat gamma;  // p x m, P(trait t affected | I = j)
    Mat fitted; // n x m, X E[b]
};

// Sum of L multi-trait single effects
struct shared_regression_t {

    using RowVec = typename Eigen::internal::plain_row_type<Mat>::type;

    explicit shared_regression_t(const Index num_sample,
                                 const Index num_output,
                                 const Index num_feature,
                                 const Index levels,
                                 const Scalar vv,
                                 const Scalar q = .5,
                                 const Scalar pi0 = .5)
        : n(num_sample)
        , m(num_output)
        , p(num_feature)
        , lvl(levels)
        , shared_pip_pl(Mat::Zero(p, lvl))
        , shared_pip_lm(Mat::Zero(lvl, m))
        , fitted_nm(Mat::Zero(n, m))
        , partial_nm(Mat::Zero(n, m))
        , residvar_m(RowVec::Ones(m))
        , prior_var(RowVec::Constant(lvl, vv))
        , lfsr_lm(Mat::Ones(lvl, m))
        , trait_prior(q)
        , null_prior(pi0)
    {
        effects.reserve(lvl);
        for (Index l = 0; l < lvl; ++l) {
            effects.emplace_back(n, p, m);
        }
    }

    const Index n, m, p, lvl;

    Mat shared_pip_pl;  // p x L, P(I_l = j)
    Mat shared_pip_lm;  // L x m, P(effect l acts on trait t)
    Mat fitted_nm;      // n x m, sum of the effects' fitted values
    Mat partial_nm;     // n x m, partial residuals of the current effect
    RowVec residvar_m;  // 1 x m, residual variance per trait
    RowVec prior_var;   // 1 x L, prior variance per effect
    Mat lfsr_lm;        // L x m, local false sign rate
    Scalar trait_prior; // q, prior probability that a trait is affected
    Scalar null_prior;  // pi0, prior probability of no effect

    std::vector<effect_level_t> effects;

    // one p x m matrix per level, e.g. collect(&effect_level_t::mean)
    std::vector<Mat> collect(Mat effect_level_t::*field) const
    {
        std::vector<Mat> ret;
        ret.reserve(lvl);
        for (const auto &e : effects) {
            ret.emplace_back(e.*field);
        }
        return ret;
    }
};

// Remove effect l from the fit; partial_nm = Y - (other effects)
template <typename Derived>
void
discount_model_stat(shared_regression_t &model,
                    const Eigen::MatrixBase<Derived> &Y,
                    const Index l)
{
    model.fitted_nm -= model.effects.at(l).fitted;
    model.partial_nm = Y - model.fitted_nm;
}

// Put the newly fitted single effect back as effect l
inline void
update_model_stat(shared_regression_t &model,
                  const shared_effect_stat_t &stat,
                  const Index l)
{
    effect_level_t &e = model.effects.at(l);
    model.shared_pip_pl.col(l) = stat.alpha_p;
    model.shared_pip_lm.row(l) = stat.alpha_p.transpose() * stat.gamma_pm;
    model.prior_var(l) = stat.v0;
    e.gamma = stat.gamma_pm;
    e.mean = stat.post_mean_pm;
    e.var = stat.post_var_pm;
    e.lbf = stat.lbf_pm;
    e.z = stat.mle_mean_pm.cwiseProduct(stat.prec_pm.cwiseSqrt());
    e.fitted = stat.fitted_nm;
    model.fitted_nm += e.fitted;
}

template <typename Derived>
Mat
model_residuals(const shared_regression_t &model,
                const Eigen::MatrixBase<Derived> &Y)
{
    return Y - model.fitted_nm;
}

// sigma2[t] <- (1 - rate) sigma2[t] + rate * mean_i resid[i,t]^2
template <typename Derived>
void
calibrate_residual_variance(shared_regression_t &model,
                            const Eigen::MatrixBase<Derived> &resid,
                            const Scalar update_rate = .1)
{
    shared_regression_t::RowVec mse_m(model.m);
    colsum_safe(resid.array().square().matrix(), mse_m);
    mse_m /= static_cast<Scalar>(model.n);
    model.residvar_m =
        model.residvar_m * (1 - update_rate) + mse_m * update_rate;
}

// Local false sign rate of effect l on trait t,
// lfsr = min(P(b >= 0), P(b <= 0)) = 1 - max(P(b > 0), P(b < 0)),
// with P(b > 0) = sum_j alpha[j] gamma[j,t] P(b > 0 | I = j, trait affected)
// and the remaining mass on b = 0.
inline void
calibrate_lfsr(shared_regression_t &model, const Scalar v0 = 1e-16)
{
    auto prob_pos = [](const Scalar mu, const Scalar v) -> Scalar {
        return R::pnorm(0, mu, std::sqrt(v), false, false);
    };
    for (Index l = 0; l < model.lvl; ++l) {
        const effect_level_t &e = model.effects.at(l);
        const Mat pos_pm =
            e.mean.binaryExpr((e.var.array() + v0).matrix(), prob_pos);
        // P(b > 0) and P(b < 0); shared_pip_lm holds sum_j alpha gamma
        const shared_regression_t::RowVec pos_t =
            model.shared_pip_pl.col(l).transpose() *
            e.gamma.cwiseProduct(pos_pm);
        const shared_regression_t::RowVec neg_t =
            model.shared_pip_lm.row(l) - pos_t;
        model.lfsr_lm.row(l) = 1 - pos_t.array().max(neg_t.array());
    }
}

// Empirical Bayes update of the trait prior q, under the prior conditioned
// on at least one affected trait (see mt_trait_prior_mstep). Left unchanged
// for a single trait, where q drops out, and when no effect carries weight.
inline void
calibrate_trait_prior(shared_regression_t &model)
{
    if (model.m < 2) {
        return;
    }
    const Scalar num = model.shared_pip_lm.sum();
    const Scalar denom =
        model.shared_pip_pl.sum() * static_cast<Scalar>(model.m);
    if (!(denom > 0)) {
        return;
    }
    model.trait_prior = mt_trait_prior_mstep(num / denom, model.m);
}

// Fit effect l to the partial residuals of the others; returns its score
template <typename Derived1, typename Derived2>
Scalar
update_effect(shared_regression_t &model,
              shared_effect_stat_t &stat,
              const Eigen::MatrixBase<Derived1> &X,
              const Eigen::MatrixBase<Derived2> &Y,
              const Index l,
              const bool local_residual = false,
              const bool do_update_prior = false)
{
    discount_model_stat(model, Y, l);

    // local residual variance: prone to overfitting
    if (local_residual) {
        calibrate_residual_variance(model, model.partial_nm);
    }

    stat.q = model.trait_prior;
    stat.pi0 = model.null_prior;
    const Scalar score = SER(X,
                             model.partial_nm,
                             model.residvar_m,
                             model.prior_var(l),
                             stat,
                             do_update_prior);

    update_model_stat(model, stat, l);
    return score;
}

// One sweep over all effects
template <typename Derived1, typename Derived2>
Scalar
update_shared_regression(shared_regression_t &model,
                         shared_effect_stat_t &stat,
                         const Eigen::MatrixBase<Derived1> &X,
                         const Eigen::MatrixBase<Derived2> &Y,
                         const bool local_residual = false,
                         const bool do_update_prior = false,
                         const bool do_update_trait_prior = false)
{
    Scalar score = 0.;
    for (Index l = 0; l < model.lvl; ++l) {
        score += update_effect(model,
                               stat,
                               X,
                               Y,
                               l,
                               local_residual,
                               do_update_prior);
    }

    if (!local_residual) {
        calibrate_residual_variance(model, Y - model.fitted_nm);
    }

    if (do_update_trait_prior) {
        calibrate_trait_prior(model);
    }

    return score;
}

#endif
