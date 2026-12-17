#include "mtSusie.hh"

//' Estimate a multi-trait Sum of Single Effect regression model
//'
//' @param x          design matrix
//' @param y          output matrix
//' @param levels     number of "single" effects
//' @param max_iter   maximum iterations
//' @param min_iter   minimum iterations
//' @param tol        tolerance
//' @param prior_var  prior variance; used only when `update_prior` is false
//' @param trait_prior prior probability `q` that an effect acts on a trait
//' @param null_prior prior probability that an effect is absent
//' @param update_trait_prior estimate `q` by empirical Bayes
//' @param min_pip_cutoff minimum PIP cutoff in building credible sets
//' @param full_stat keep full statistics
//' @param local_residual locally calculate residuals
//' @param update_prior choose each level's prior variance by
//'   empirical Bayes; 0 means the level has no effect
//' @param verbose log every iteration
//'
//'
//' @return a list
//' \item{alpha.p}{`p x L`: probability that level l is variant j; each column
//'   sums to one minus the probability of no effect}
//' \item{alpha.m}{`L x m`: probability that level l acts on trait t}
//' \item{resid.var}{`1 x m`: residual variance per trait}
//' \item{prior.var}{`1 x L`: prior variance of each level's effect; 0
//'   for a level with no effect}
//' \item{trait.prior}{prior probability `q` that an effect acts on a trait
//'   (estimated if requested)}
//' \item{null.prior}{prior probability that a level carries no effect}
//' \item{n, m, p, L}{numbers of samples, traits, variants and levels}
//' \item{gamma, mu, var, lbf, z}{only with full statistics: lists of `p x m`
//'   matrices per level, the trait probabilities given the variant, the
//'   posterior mean and variance given inclusion, the per-trait log Bayes
//'   factors and the z-scores}
//' \item{cs}{credible sets (use `data.table::setDT` to assemble), described
//'   below}
//' \item{score}{expected log-likelihood at each iteration}
//' \item{fitted}{`n x m` fitted values}
//' \item{residuals}{`n x m` residuals}
//'
//' In `cs`, each row is a (variant, trait, level):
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
             const bool update_trait_prior = false,
             const bool verbose = true)
{
    ASSERT_RETL(valid_priors(trait_prior, null_prior),
                "need 0 < trait_prior < 1 and 0 <= null_prior < 1");

    const Mat xx = finite_or_zero(Rcpp::as<Mat>(x));
    const Mat yy = Rcpp::as<Mat>(y);
    ASSERT_RETL(xx.cols() > 0 && yy.cols() > 0, "x and y need columns");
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
            if (verbose) {
                TLOG("Converged at " << iter << ", " << score.back());
            }
            break;
        }
        if (verbose) {
            TLOG("mtSusie [" << iter << "] " << score.back());
        }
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

    if (verbose) {
        TLOG("Done");
    }
    return ret;
}
