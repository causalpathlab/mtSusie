#include "mtSusie.hh"

//' Estimate a multi-trait Sum of Single Effect regression model
//'
//' @param x          design matrix
//' @param y          output matrix
//' @param levels     number of "single" effects
//' @param max_iter   maximum iterations
//' @param min_iter   minimum iterations
//' @param tol        tolerance
//' @param prior_var  prior variance
//' @param trait_prior prior probability `q` that an effect acts on a trait
//' @param null_prior prior probability that an effect is absent
//' @param update_trait_prior estimate `q` by empirical Bayes
//' @param min_pip_cutoff minimum PIP cutoff in building credible sets
//' @param full_stat keep full statistics
//' @param local_residual locally calculate residuals
//' @param update_prior update prior variance or not
//'
//'
//' @return a list of mtSusie results
//' \item{alpha}{Posterior probability of variant across `p x level`}
//' \item{resid.var}{residual variance `level x traits`}
//' \item{prior.var}{prior variance `1 x traits`}
//' \item{alpha.p}{`p x level` probability that the effect is variable j;
//'  each column sums to one minus the probability of no effect}
//' \item{alpha.m}{`level x traits` probability that the effect acts on the
//'  trait}
//' \item{gamma}{a list of `p x m` probabilities that trait t is affected,
//'  given variable j}
//' \item{trait.prior}{trait prior `q` at the end of fitting}
//' \item{mu}{a list of `p x m` mean parameters}
//' \item{var}{a list of `p x m` variance parameters}
//' \item{lbf}{a list of `p x m` log-Bayes Factors}
//' \item{z}{a list of `p x m` z-scores}
//' \item{n}{number of samples}
//' \item{m}{number of traits/outputs}
//' \item{p}{number of variants}
//' \item{L}{number of layers/levels}
//'
//' \item{cs}{credible sets (use `data.table::setDT` to assemble)}
//'
//' In the `cs`, we have
//' \item{variant}{variant indexes `[1 .. p]`}
//' \item{trait}{trait indexes `[1 .. m]`}
//' \item{level}{levels `[1 .. L]`}
//' \item{alpha}{probability that the effect is variable j and acts on the
//'  trait}
//' \item{gamma}{probability that the trait is affected, given variable j}
//' \item{mean}{univariate mean}
//' \item{var}{univariate var}
//' \item{z}{univariate z-score}
//' \item{lfsr}{local false sign rate}
//'
// [[Rcpp::export]]
Rcpp::List
fit_mt_susie(const Rcpp::NumericMatrix x,
             const Rcpp::NumericMatrix y,
             const std::size_t levels = 15,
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
             const bool update_prior = false,
             const bool update_trait_prior = false)
{
    ASSERT_RETL(valid_priors(trait_prior, null_prior),
                "need 0 < trait_prior < 1 and 0 <= null_prior < 1");

    const Mat xx = finite_or_zero(Rcpp::as<Mat>(x));
    const Mat yy = Rcpp::as<Mat>(y);
    ASSERT_RETL(yy.rows() == xx.rows(),
                "y and x have different numbers of rows");

    shared_regression_t model(yy.rows(),
                              yy.cols(),
                              xx.cols(),
                              levels,
                              prior_var,
                              trait_prior,
                              null_prior);
    shared_effect_stat_t stat(xx.cols(), yy.cols());

    std::vector<Scalar> score;
    score.reserve(max_iter);

    for (Index iter = 0; iter < static_cast<Index>(max_iter); ++iter) {
        score.emplace_back(update_shared_regression(model,
                                                    stat,
                                                    xx,
                                                    yy,
                                                    local_residual,
                                                    update_prior,
                                                    update_trait_prior));
        if (has_converged(score, iter, min_iter, tol)) {
            TLOG("Converged at " << iter << ", " << score.back());
            break;
        }
        TLOG("mtSusie [" << iter << "] " << score.back());
        if (user_interrupted(iter)) {
            break;
        }
    }

    Rcpp::List ret = mt_susie_output(model, full_stat);
    ret["cs"] = mt_susie_credible_sets(model,
                                       coverage,
                                       pip_cutoff_or_default(min_pip_cutoff,
                                                             xx.cols()));
    ret["score"] = score;
    ret["fitted"] = model.fitted_nm;
    ret["residuals"] = model_residuals(model, yy);

    TLOG("Done");
    return ret;
}
