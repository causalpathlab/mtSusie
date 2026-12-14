#include "mtSusie.hh"

//' Estimate mtSusie regression model with an interaction matrix
//'
//' @param x                design matrix
//' @param y                output matrix
//' @param w                interaction matrix
//' @param levels_per_wx    number of "single" effects for w*x terms
//' @param levels_per_w     number of "single" effects for w terms
//' @param levels_per_x     number of "single" effects for x terms
//' @param max_iter         maximum iterations
//' @param min_iter         minimum iterations
//' @param tol              tolerance
//' @param prior_var        prior variance; used only when
//'   `update_prior` is false
//' @param trait_prior      prior probability `q` that an effect acts on a trait
//' @param null_prior       prior probability that an effect is absent
//' @param min_pip_cutoff   minimum PIP cutoff in building credible sets
//' @param full_stat        keep full statistics
//' @param local_residual   locally calculate residuals
//' @param update_prior     choose each level's prior variance by
//'   empirical Bayes; 0 means the level has no effect
//'
//'
//' @return a list. The model entries describe the W x X effects; with
//'   `K = ncol(W)`, level `K * (l - 1) + k` is the l-th effect of the
//'   interaction with `W[, k]`.
//' \item{alpha.p}{`p x L`: probability that level l is variant j; each column
//'   sums to one minus the probability of no effect}
//' \item{alpha.m}{`L x m`: probability that level l acts on trait t}
//' \item{resid.var}{`1 x m`: residual variance per trait}
//' \item{prior.var}{`1 x L`: prior variance of each level's effect; 0
//'   for a level with no effect}
//' \item{trait.prior}{prior probability `q` that an effect acts on a trait}
//' \item{null.prior}{prior probability that a level carries no effect}
//' \item{n, m, p, L}{numbers of samples, traits, variants and levels}
//' \item{gamma, mu, var, lbf, z}{only with full statistics: lists of `p x m`
//'   matrices per level, the trait probabilities given the variant, the
//'   posterior mean and variance given inclusion, the per-trait log Bayes
//'   factors and the z-scores}
//' \item{interaction}{`W` column of each W x X level}
//' \item{cs.wx}{credible sets of the W x X effects, with an extra column
//'   `interaction`}
//' \item{cs.x}{credible sets of the X effects}
//' \item{cs.w}{credible sets of the W effects}
//' \item{score}{expected log-likelihood of the W x X effects at each iteration}
//' \item{fitted}{`n x m` fitted values of the W x X effects}
//' \item{residuals}{`n x m` residuals of Y after the W x X effects}
//'
//' In each credible-set table, a row is a (variant, trait, level):
//' \item{variant}{variant index `[1 .. p]`}
//' \item{trait}{trait index `[1 .. m]`}
//' \item{level}{level index `[1 .. L]`}
//' \item{alpha}{probability that the level is this variant and acts on this
//'   trait}
//' \item{gamma}{probability that the trait is affected, given the variant}
//' \item{level.prob}{probability that the level carries an effect at all;
//'   filter on it to drop empty levels}
//' \item{mean}{posterior mean of the effect, given the variant and the trait
//'   are affected}
//' \item{sd}{posterior standard deviation, given the same}
//' \item{lbf}{per-trait log Bayes factor}
//' \item{z}{z-score on the partial residuals}
//' \item{lfsr}{local false sign rate of the level's effect on the trait,
//'   pooled over the variants in the set; signs are compared across
//'   variants, so they must share an allele coding, and variants in
//'   negative LD split the sign and raise lfsr even for a clear effect
//'   (see `mean` for each variant's sign)}
//'
// [[Rcpp::export]]
Rcpp::List
fit_mt_interaction_susie(const Rcpp::NumericMatrix x,
                         const Rcpp::NumericMatrix y,
                         const Rcpp::NumericMatrix w,
                         const std::size_t levels_per_wx = 5,
                         const std::size_t levels_per_w = 1,
                         const std::size_t levels_per_x = 1,
                         const std::size_t max_iter = 100,
                         const std::size_t min_iter = 1,
                         const double coverage = .9,
                         const double tol = 1e-4,
                         const double prior_var = 0.1,
                         const double trait_prior = 0.5,
                         const double null_prior = 0.5,
                         Rcpp::Nullable<double> min_pip_cutoff = R_NilValue,
                         const bool full_stat = true,
                         const bool local_residual = false,
                         const bool update_prior = false)
{
    ASSERT_RETL(valid_priors(trait_prior, null_prior),
                "need 0 < trait_prior < 1 and 0 <= null_prior < 1");
    ASSERT_RETL(levels_per_wx > 0, "at least one level per W*X term");

    const Mat xx = finite_or_zero(Rcpp::as<Mat>(x));
    const Mat ww = finite_or_zero(Rcpp::as<Mat>(w));
    const Mat yy = Rcpp::as<Mat>(y);
    ASSERT_RETL(ww.rows() == xx.rows(),
                "w and x have different numbers of rows");
    ASSERT_RETL(xx.cols() > 0 && ww.cols() > 0 && yy.cols() > 0,
                "x, w and y need columns");
    ASSERT_RETL(yy.rows() == xx.rows(),
                "y and x have different numbers of rows");

    const Index n = yy.rows(), m = yy.cols();
    const Index K = ww.cols();

    shared_regression_t
        model_w(n, m, K, levels_per_w, prior_var, trait_prior, null_prior);
    shared_effect_stat_t stat_w(K, m);

    shared_regression_t model_x(n,
                                m,
                                xx.cols(),
                                levels_per_x,
                                prior_var,
                                trait_prior,
                                null_prior);
    shared_effect_stat_t stat_x(xx.cols(), m);

    // level l * K + k is the l-th effect of the interaction with W[, k]
    shared_regression_t model_wx(n,
                                 m,
                                 xx.cols(),
                                 levels_per_wx * K,
                                 prior_var,
                                 trait_prior,
                                 null_prior);
    shared_effect_stat_t stat_wx(xx.cols(), m);

    Mat Y(n, m);          // response with the other two models removed
    Mat WX(n, xx.cols()); // x[i,j] * w[i,k] for the current k

    std::vector<Scalar> score_vec;
    score_vec.reserve(max_iter);

    for (Index iter = 0; iter < static_cast<Index>(max_iter); ++iter) {

        // 1. Y ~ W
        Y = yy - model_x.fitted_nm - model_wx.fitted_nm;
        update_shared_regression(model_w,
                                 stat_w,
                                 ww,
                                 Y,
                                 local_residual,
                                 update_prior);

        // 2. Y ~ X
        Y = yy - model_w.fitted_nm - model_wx.fitted_nm;
        update_shared_regression(model_x,
                                 stat_x,
                                 xx,
                                 Y,
                                 local_residual,
                                 update_prior);

        // 3. Y ~ X * W; the score tracks this part only
        Y = yy - model_w.fitted_nm - model_x.fitted_nm;
        Scalar score = 0.;
        for (Index k = 0; k < K; ++k) {
            WX = xx.array().colwise() * ww.col(k).array();
            for (Index l = 0; l < static_cast<Index>(levels_per_wx); ++l) {
                score += update_effect(model_wx,
                                       stat_wx,
                                       WX,
                                       Y,
                                       l * K + k,
                                       local_residual,
                                       update_prior);
            }
        }
        if (!local_residual) {
            calibrate_residual_variance(model_wx, Y - model_wx.fitted_nm);
        }

        score_vec.emplace_back(score);
        if (has_converged(score_vec, iter, min_iter, tol)) {
            TLOG("Converged at " << iter << ", " << score);
            break;
        }
        TLOG("mtSusie [" << iter << "] " << score);
        if (user_interrupted(iter)) {
            break;
        }
    }

    const Scalar pip_cutoff = pip_cutoff_or_default(min_pip_cutoff, xx.cols());

    Rcpp::List ret = mt_susie_output(model_wx, full_stat);
    ret["cs.x"] = mt_susie_credible_sets(model_x, coverage, pip_cutoff);
    ret["cs.w"] = mt_susie_credible_sets(model_w, coverage, pip_cutoff);

    // W column of each interaction level (1-based)
    std::vector<int> inter_names;
    for (Index i = 0; i < model_wx.lvl; ++i) {
        inter_names.emplace_back(i % K + 1);
    }
    ret["interaction"] = inter_names;

    Rcpp::List cs_inter =
        mt_susie_credible_sets(model_wx, coverage, pip_cutoff);
    {
        const auto level_vec = Rcpp::as<std::vector<int>>(cs_inter["level"]);
        std::vector<int> cs_names;
        cs_names.reserve(level_vec.size());
        for (const int l : level_vec) {
            cs_names.emplace_back(inter_names.at(l - 1));
        }
        cs_inter["interaction"] = cs_names;
    }

    ret["cs.wx"] = cs_inter;
    ret["score"] = score_vec;
    ret["fitted"] = model_wx.fitted_nm;
    ret["residuals"] = model_residuals(model_wx, yy);

    TLOG("Done");
    return ret;
}
