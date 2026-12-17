#' @rdname susie_cs
#'
#' @title Consolidate SuSiE credible sets across all output variables
#'
#' @param X n x p design matrix
#' @param Y n x m output matrix
#' @param L levels or expected num of independent factors (default: 5)
#' 
#' @param max.iter maximum iterations (default: 100)
#' @param min.iter minimum iterations (default: 5)
#' @param tol tolerance level check convergence (default: 1e-8)
#' @param coverage targeted PIP coverage per each level (default: 0.9)
#' @param min.pip.cutoff min PIP to report (default: 1/p)
#' @param prior.var prior level variance, one value shared by all traits, so
#'   standardize the columns of Y; used only when `update.prior = FALSE`
#'   (default: 1e-2)
#' @param output.full.stat output every bit of the results (default: FALSE)
#' @param local.residual calculate residual variance locally (default: FALSE)
#' @param update.prior choose each level's prior variance by empirical
#'   Bayes; a level whose best prior variance is 0 has no effect: its
#'   `alpha.p` is 0 and it has no credible set (default: TRUE)
#' @param null.prior prior probability that a level carries no effect (default: 0, classic SuSiE)
#'
#' @return the credible sets of univariate SuSiE fits, one per column of Y,
#'   concatenated (use `data.table::setDT` to assemble):
#' \item{variant}{variant index `[1 .. p]`}
#' \item{trait}{column of Y the set was fitted to}
#' \item{level}{level index `[1 .. L]`}
#' \item{alpha}{probability that the level is this variant and acts on this
#'   trait}
#' \item{gamma}{probability that the trait is affected, given the variant}
#' \item{level.prob}{probability that the level carries an effect at all;
#'   filter on it to drop empty levels}
#' \item{mean}{posterior mean of the effect, given the variant and the trait
#'   are affected}
#' \item{sd}{posterior standard deviation, given the same}
#' \item{lbf}{per-trait log Bayes factor}
#' \item{z}{z-score on the partial residuals}
#' \item{lfsr}{local false sign rate of the level's effect on the trait,
#'   pooled over the variants in the set; signs are compared across
#'   variants, so they must share an allele coding, and variants in
#'   negative LD split the sign and raise lfsr even for a clear effect
#'   (see `mean` for each variant's sign)}
#'
#' @export
#' 
susie_cs <- function(X, Y, L = 5,
                     max.iter = 100,
                     min.iter = 5,
                     tol = 1e-8,
                     coverage = .9,
                     min.pip.cutoff = NULL,
                     prior.var = 1e-2,
                     output.full.stat = FALSE,
                     local.residual = FALSE,
                     update.prior = TRUE,
                     null.prior = 0){

    message("Fitting Susie ...")

    ret <- list()
    for (jj in seq_len(ncol(Y))) {
        .temp <- fit_mt_susie(X, Y[, jj, drop = F], levels=L,
                              max_iter = max.iter,
                              min_iter = min.iter,
                              coverage = coverage,
                              tol = tol,
                              prior_var = prior.var,
                              min_pip_cutoff = min.pip.cutoff,
                              full_stat = output.full.stat,
                              local_residual = local.residual,
                              update_prior = update.prior,
                              null_prior = null.prior)
        cs.j <- .temp$cs
        cs.j$trait <- rep(jj, length(cs.j$variant))
        for (k in names(cs.j)) {
            ret[[k]] <- c(ret[[k]], cs.j[[k]])
        }
    }

    message("Done")
    return(ret)
}

#' @rdname mt_susie
#'
#' @title Fit multi-trait SuSiE across several regression models
#'
#' @param X n x p design matrix
#' @param Y n x m output matrix
#' @param L levels or expected num of independent factors (default: 5)
#' 
#' @param max.iter maximum iterations (default: 100)
#' @param min.iter minimum iterations (default: 5)
#' @param tol tolerance level check convergence (default: 1e-8)
#' @param coverage targeted PIP coverage per each level (default: 0.9)
#' @param min.pip.cutoff min PIP to report (default: 1/p)
#' @param prior.var prior level variance, one value shared by all traits, so
#'   standardize the columns of Y; used only when `update.prior = FALSE`
#'   (default: 1e-2)
#' @param update.prior choose each level's prior variance by empirical
#'   Bayes; a level whose best prior variance is 0 has no effect: its
#'   `alpha.p` is 0 and it has no credible set (default: TRUE)
#' @param trait.prior prior probability `q` that an effect acts on a trait (default: 0.5)
#' @param null.prior prior probability that an effect is absent (default: 0.5)
#' @param update.trait.prior estimate trait.prior by empirical Bayes (default: FALSE)
#' @param output.full.stat output every bit of the results (default: FALSE)
#' @param local.residual calculate residual variance locally (default: FALSE)
#' @param verbose log the fit's progress (default: TRUE)
#'
#' @return a list
#' \item{alpha.p}{`p x L`: probability that level l is variant j; each column
#'   sums to one minus the probability of no effect}
#' \item{alpha.m}{`L x m`: probability that level l acts on trait t}
#' \item{resid.var}{`1 x m`: residual variance per trait}
#' \item{prior.var}{`1 x L`: prior variance of each level's effect; 0
#'   for a level with no effect}
#' \item{trait.prior}{prior probability `q` that an effect acts on a trait
#'   (estimated if requested)}
#' \item{null.prior}{prior probability that a level carries no effect}
#' \item{n, m, p, L}{numbers of samples, traits, variants and levels}
#' \item{gamma, mu, var, lbf, z}{only with full statistics: lists of `p x m`
#'   matrices per level, the trait probabilities given the variant, the posterior
#'   mean and variance given inclusion, the per-trait log Bayes factors and the
#'   z-scores}
#' \item{cs}{credible sets (use `data.table::setDT` to assemble), described
#'   below}
#' \item{score}{expected log-likelihood at each iteration}
#' \item{fitted}{`n x m` fitted values}
#' \item{residuals}{`n x m` residuals}
#'
#' In `cs`, each row is a (variant, trait, level):
#' \item{variant}{variant index `[1 .. p]`}
#' \item{trait}{trait index `[1 .. m]`}
#' \item{level}{level index `[1 .. L]`}
#' \item{alpha}{probability that the level is this variant and acts on this
#'   trait}
#' \item{gamma}{probability that the trait is affected, given the variant}
#' \item{level.prob}{probability that the level carries an effect at all;
#'   filter on it to drop empty levels}
#' \item{mean}{posterior mean of the effect, given the variant and the trait
#'   are affected}
#' \item{sd}{posterior standard deviation, given the same}
#' \item{lbf}{per-trait log Bayes factor}
#' \item{z}{z-score on the partial residuals}
#' \item{lfsr}{local false sign rate of the level's effect on the trait,
#'   pooled over the variants in the set; signs are compared across
#'   variants, so they must share an allele coding, and variants in
#'   negative LD split the sign and raise lfsr even for a clear effect
#'   (see `mean` for each variant's sign)}
#'
#' @import Rcpp
#' @import RcppEigen
#' 
#' @export
#'
mt_susie <- function(X, Y, L=5,
                     max.iter = 100,
                     min.iter = 5,
                     tol = 1e-8,
                     coverage = .9,
                     min.pip.cutoff = NULL,
                     prior.var = 1e-2,
                     output.full.stat = FALSE,
                     local.residual = FALSE,
                     update.prior = TRUE,
                     trait.prior = 0.5,
                     null.prior = 0.5,
                     update.trait.prior = FALSE,
                     verbose = TRUE) {

    if (verbose) message("Fitting mtSusie ...")

    ret <- fit_mt_susie(X, Y, levels=L,
                        max_iter = max.iter,
                        min_iter = min.iter,
                        coverage = coverage,
                        tol = tol,
                        prior_var = prior.var,
                        min_pip_cutoff = min.pip.cutoff,
                        full_stat = output.full.stat,
                        local_residual = local.residual,
                        update_prior = update.prior,
                        trait_prior = trait.prior,
                        null_prior = null.prior,
                        update_trait_prior = update.trait.prior,
                        verbose = verbose)

    if (verbose) message("Done")
    return(ret)
}

#' @rdname mt_susie_inter
#'
#' @title Fit multi-trait SuSiE with interaction effects
#'
#' @param X n x p design matrix
#' @param Y n x m output matrix
#' @param W n x k interaction terms matrix
#' @param L.wx levels for each interaction W x X (default: 5)
#' @param L.x levels for X (default: 1)
#' @param L.w levels for W (default: 1)
#' 
#' @param max.iter maximum iterations (default: 100)
#' @param min.iter minimum iterations (default: 5)
#' @param tol tolerance level check convergence (default: 1e-8)
#' @param coverage targeted PIP coverage per each level (default: 0.9)
#' @param min.pip.cutoff min PIP to report (default: 1/p)
#' 
#' @param prior.var prior level variance, one value shared by all traits, so
#'   standardize the columns of Y; used only when `update.prior = FALSE`
#'   (default: 1e-2)
#' @param update.prior choose each level's prior variance by empirical
#'   Bayes; a level whose best prior variance is 0 has no effect: its
#'   `alpha.p` is 0 and it has no credible set (default: TRUE)
#' @param trait.prior prior probability `q` that an effect acts on a trait (default: 0.5)
#' @param null.prior prior probability that an effect is absent (default: 0.5)
#' @param output.full.stat output every bit of the results (default: FALSE)
#' @param local.residual calculate residual variance locally (default: FALSE)
#'
#' @return a list. The model entries describe the W x X effects; with
#'   `K = ncol(W)`, level `K * (l - 1) + k` is the l-th effect of the
#'   interaction with `W[, k]`.
#' \item{alpha.p}{`p x L`: probability that level l is variant j; each column
#'   sums to one minus the probability of no effect}
#' \item{alpha.m}{`L x m`: probability that level l acts on trait t}
#' \item{resid.var}{`1 x m`: residual variance per trait}
#' \item{prior.var}{`1 x L`: prior variance of each level's effect; 0
#'   for a level with no effect}
#' \item{trait.prior}{prior probability `q` that an effect acts on a trait}
#' \item{null.prior}{prior probability that a level carries no effect}
#' \item{n, m, p, L}{numbers of samples, traits, variants and levels}
#' \item{gamma, mu, var, lbf, z}{only with full statistics: lists of `p x m`
#'   matrices per level, the trait probabilities given the variant, the posterior
#'   mean and variance given inclusion, the per-trait log Bayes factors and the
#'   z-scores}
#' \item{interaction}{`W` column of each W x X level}
#' \item{cs.wx}{credible sets of the W x X effects, with an extra column
#'   `interaction`}
#' \item{cs.x}{credible sets of the X effects}
#' \item{cs.w}{credible sets of the W effects}
#' \item{score}{expected log-likelihood of the W x X effects at each iteration}
#' \item{fitted}{`n x m` fitted values of the W x X effects}
#' \item{residuals}{`n x m` residuals of Y after the W x X effects}
#'
#' In each credible-set table, a row is a (variant, trait, level):
#' \item{variant}{variant index `[1 .. p]`}
#' \item{trait}{trait index `[1 .. m]`}
#' \item{level}{level index `[1 .. L]`}
#' \item{alpha}{probability that the level is this variant and acts on this
#'   trait}
#' \item{gamma}{probability that the trait is affected, given the variant}
#' \item{level.prob}{probability that the level carries an effect at all;
#'   filter on it to drop empty levels}
#' \item{mean}{posterior mean of the effect, given the variant and the trait
#'   are affected}
#' \item{sd}{posterior standard deviation, given the same}
#' \item{lbf}{per-trait log Bayes factor}
#' \item{z}{z-score on the partial residuals}
#' \item{lfsr}{local false sign rate of the level's effect on the trait,
#'   pooled over the variants in the set; signs are compared across
#'   variants, so they must share an allele coding, and variants in
#'   negative LD split the sign and raise lfsr even for a clear effect
#'   (see `mean` for each variant's sign)}
#'
#' @import Rcpp
#' @import RcppEigen
#' 
#' @export
#'
mt_susie_inter <- function(X, Y, W,
                           L.wx = 5,
                           L.x = 1,
                           L.w = 1,
                           max.iter = 100,
                           min.iter = 5,
                           tol = 1e-8,
                           coverage = .9,
                           min.pip.cutoff = NULL,
                           prior.var = 1e-2,
                           output.full.stat = FALSE,
                           local.residual = FALSE,
                           update.prior = TRUE,
                           trait.prior = 0.5,
                           null.prior = 0.5) {

    message("Fitting mtSusie ...")

    ret <- fit_mt_interaction_susie(X, Y, W,
                                    levels_per_wx = L.wx,
                                    levels_per_w = L.w,
                                    levels_per_x = L.x,
                                    max_iter = max.iter,
                                    min_iter = min.iter,
                                    coverage = coverage,
                                    tol = tol,
                                    prior_var = prior.var,
                                    min_pip_cutoff = min.pip.cutoff,
                                    full_stat = output.full.stat,
                                    local_residual = local.residual,
                                    update_prior = update.prior,
                                    trait_prior = trait.prior,
                                    null_prior = null.prior)

    message("Done")
    return(ret)
}
