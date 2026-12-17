#' @rdname colocalization_guided_susie
#'
#' @title Choose single-trait or multi-trait SuSiE for each trait by
#'   colocalization
#'
#' @description
#' Fits single-trait SuSiE to each trait and multi-trait SuSiE to all of
#' them, then reports each trait from one of the two fits. Multi-trait SuSiE
#' gains power when traits share causal variants and loses it when they do
#' not, so a trait takes the multi-trait result only if one of its
#' single-trait credible sets colocalizes with another trait's.
#'
#' @details
#' Take one single effect from each of two traits, with posterior
#' probabilities `a` and `b` over the `p` variants, and `S = sum(a * b)`.
#' The Bayes factor of one shared causal variant against two distinct ones
#' is `(p - 1) * S / (1 - S)`, with uniform priors over variants and
#' independent residuals. This is the comparison of H4 with H3 in coloc
#' (Giambartolomei et al. 2014), applied to SuSiE's effects as in Wallace
#' (2021). Two effects, each with a credible set, colocalize if it is above
#' 1: at even prior odds, sharing is then the likelier of the two.
#'
#' * A trait with a credible set that colocalizes with another trait's takes
#'   the multi-trait result.
#' * A trait with credible sets, none of which does, takes the single-trait
#'   result.
#' * A trait with no credible set takes the multi-trait result if any two
#'   traits colocalize, and the single-trait result otherwise.
#'
#' The single-trait credible sets used here have 95% coverage, a smallest
#' absolute correlation between their variants of at least 0.5, and a
#' posterior probability of at least 95% that the effect exists, at even
#' prior odds. `coverage` only sets the credible sets in the output.
#'
#' An interrupt ends the fit in progress, with a warning; the remaining fits
#' still run, and the results use the unfinished fit.
#'
#' Limitations:
#' * `pip` comes from a choice between two fits, so it is not the posterior
#'   probability of one model.
#' * A trait with both a shared and a trait-specific effect takes the
#'   multi-trait result and can lose the trait-specific one; compare
#'   `pip.single`.
#' * Distinct causal variants in strong LD can be taken for a shared one.
#' * The residuals are assumed independent between traits. Regress shared
#'   covariates out of `X` and `Y` first.
#'
#' @param X n x p design matrix: the variants of one LD block. Its columns
#'   are centred before fitting; a constant one is left out, with `pip` 0
#' @param Y n x m output matrix. Its columns are standardized before fitting,
#'   and effects are reported on the original scale. In `X` and `Y`, a
#'   missing value is replaced by the mean of its column
#' @param L levels or expected num of independent factors, in each fit
#'   (default: 5)
#' @param progress show a progress bar; the multi-trait fit is its second
#'   half (default: only in an interactive session)
#' @param ... passed on to both fits: `max.iter`, `min.iter`, `tol`,
#'   `coverage`, `min.pip.cutoff`, `prior.var`, `local.residual`,
#'   `update.prior`, `trait.prior` and `update.trait.prior`, as in
#'   [mt_susie()] and with its defaults. The last two only matter to the
#'   multi-trait fit
#'
#' @return a list
#' \item{pip}{`p x m`: posterior inclusion probability of each variant for
#'   each trait, from the fit chosen for that trait}
#' \item{selected.fit}{for each trait, the fit it was taken from: `"single"`
#'   or `"multi"`}
#' \item{pip.single, pip.multi}{`p x m`: the same from single-trait and from
#'   multi-trait SuSiE, for every trait}
#' \item{colocalization}{one row for each pair of single-trait credible sets
#'   of different traits: `trait.1`, `level.1`, `trait.2`, `level.2`, and
#'   `log.bf`, the natural log Bayes factor of a shared causal variant
#'   against distinct ones}
#' \item{cs}{credible sets of each trait from its chosen fit, with the
#'   columns described in [mt_susie()] and `fit`, `"single"` or `"multi"`;
#'   `level` counts within that fit. Not filtered by correlation. Filter on
#'   `level.prob`, at even prior odds in both fits, to drop levels without
#'   an effect}
#'
#' @references
#' Giambartolomei et al. (2014) Bayesian test for colocalisation between
#' pairs of genetic association studies using summary statistics. PLoS
#' Genetics 10(5): e1004383.
#'
#' Wallace (2021) A more accurate method for colocalisation analysis
#' allowing for multiple causal variants. PLoS Genetics 17(9): e1009440.
#'
#' @export
#'
colocalization_guided_susie <- function(X, Y, L = 5,
                                        progress = interactive(), ...) {

    X <- .centre_columns(as.matrix(X))
    Y <- as.matrix(Y)
    observed <- colMeans(is.finite(Y))
    Y <- .centre_columns(Y)
    stopifnot("X and Y need the same number of rows" = nrow(X) == nrow(Y),
              "Y needs columns" = ncol(Y) > 0)
    m <- ncol(Y)

    pip.single <- pip.multi <-
        matrix(0, ncol(X), m, dimnames = list(colnames(X), colnames(Y)))
    varies <- which(colSums(X != 0) > 0)
    stopifnot("X needs a column that varies" = length(varies) > 0)
    if (length(varies) < ncol(X)) {
        X <- X[, varies, drop = FALSE]
    }

    ## the fits start from a residual variance of one
    scale.y <- sqrt(colMeans(Y^2))
    scale.y[scale.y == 0] <- 1
    Y <- sweep(Y, 2, scale.y, "/")

    show_progress <- function(fitted) NULL
    if (progress) {
        bar <- utils::txtProgressBar(max = 2 * m, style = 3, file = stderr())
        on.exit(close(bar))
        show_progress <- function(fitted) utils::setTxtProgressBar(bar, fitted)
    }

    single <- lapply(seq_len(m), function(tt) {
        fit <- .fit_for_selection(X, Y[, tt, drop = FALSE], L,
                                  null.prior = 0, ...)
        fit$cs$trait[] <- tt
        level.prob <- apply(fit$lbf, 2, .effect_probability)
        fit$cs$level.prob <- level.prob[fit$cs$level]
        show_progress(tt)
        fit
    })
    multi <- .fit_for_selection(X, Y, L, null.prior = 0.5, ...)
    show_progress(2 * m)

    sets <- .single_trait_credible_sets(single, X)
    colocalization <- .pairwise_colocalization(sets)
    shared <- colocalization$log.bf > 1e-5 # zero, up to single precision
    selected.fit <- .choose_fit_per_trait(
        m,
        with.set = sets$trait,
        sharing = c(colocalization$trait.1[shared],
                    colocalization$trait.2[shared]))

    pip.single[varies, ] <- sapply(single, `[[`, "pip")
    pip.multi[varies, ] <- multi$pip
    pip <- pip.single
    use.multi <- selected.fit == "multi"
    pip[, use.multi] <- pip.multi[, use.multi]

    cs.multi <- multi$cs[multi$cs$trait %in% which(use.multi), , drop = FALSE]
    cs.single <- lapply(single[!use.multi], `[[`, "cs")
    cs <- do.call(rbind, c(cs.single, list(cs.multi)))
    cs$variant <- varies[cs$variant]
    ## an imputed trait value adds to the variants' variance, not to their
    ## covariance with the trait
    scale.effect <- (scale.y / observed)[cs$trait]
    cs$mean <- cs$mean * scale.effect
    cs$sd <- cs$sd * scale.effect
    cs$fit <- selected.fit[cs$trait]
    rownames(cs) <- NULL

    list(pip = pip,
         selected.fit = selected.fit,
         pip.single = pip.single,
         pip.multi = pip.multi,
         colocalization = colocalization,
         cs = cs)
}

## The models have no intercept. A missing value becomes the column's mean,
## and a constant column exactly zero, which centring alone can miss by
## rounding.
.centre_columns <- function(M) {
    M[!is.finite(M)] <- NA
    constant <- vapply(seq_len(ncol(M)), function(j) {
        x <- M[!is.na(M[, j]), j]
        all(x == x[1])
    }, NA)
    M <- M - rep(colMeans(M, na.rm = TRUE), each = nrow(M))
    M[is.na(M)] <- 0
    M[, constant] <- 0
    M
}

## One fit: its p x m PIPs, credible sets and, for one trait, p x L level
## probabilities and log Bayes factors
.fit_for_selection <- function(X, Y, L, null.prior, ...) {
    fit <- mt_susie(X, Y, L, null.prior = null.prior,
                    output.full.stat = TRUE, verbose = FALSE, ...)
    absent <- matrix(1, ncol(X), ncol(Y))
    for (l in seq_len(L)) {
        ## single precision can round the product to just above one
        absent <- absent * (1 - pmin(fit$alpha.p[, l] * fit$gamma[[l]], 1))
    }
    list(pip = 1 - absent,
         alpha = fit$alpha.p,
         lbf = if (ncol(Y) == 1) do.call(cbind, fit$lbf),
         cs = as.data.frame(fit$cs))
}

## Credible sets of the single-trait fits, for levels whose effect exists
## with posterior probability `coverage` at even prior odds, and whose
## variants are correlated. Returns the trait and level of each set, and
## alpha, a p x (number of sets) matrix of the levels' probabilities.
.single_trait_credible_sets <- function(single, X, coverage = .95) {
    trait <- level <- integer()
    alpha <- matrix(0, ncol(X), 0)
    for (tt in seq_along(single)) {
        found <- list()
        for (l in seq_len(ncol(single[[tt]]$alpha))) {
            if (.effect_probability(single[[tt]]$lbf[, l]) < coverage) {
                next
            }
            a <- single[[tt]]$alpha[, l]
            a <- a / sum(a)
            ord <- order(a, decreasing = TRUE)
            size <- which(cumsum(a[ord]) >= coverage)[1]
            variants <- sort(ord[seq_len(size)])
            if (list(variants) %in% found ||
                !.all_correlated(X[, variants, drop = FALSE])) {
                next
            }
            found <- c(found, list(variants))
            trait <- c(trait, tt)
            level <- c(level, l)
            alpha <- cbind(alpha, a, deparse.level = 0)
        }
    }
    list(trait = trait, level = level, alpha = alpha)
}

## Posterior probability that a level has an effect, at even prior odds and
## with a uniform prior over variants, from the variants' log Bayes factors
.effect_probability <- function(lbf) {
    largest <- max(lbf)
    stats::plogis(largest + log(mean(exp(lbf - largest))))
}

## Whether every two columns have an absolute correlation of at least
## min.abs.cor; a constant column is uncorrelated with any other. Comparing
## all with the first column rules out most large sets cheaply.
.all_correlated <- function(X, min.abs.cor = .5) {
    if (ncol(X) < 2) {
        return(TRUE)
    }
    correlated <- function(...) {
        r <- abs(suppressWarnings(stats::cor(...)))
        all(!is.na(r) & r >= min.abs.cor)
    }
    correlated(X[, 1], X[, -1, drop = FALSE]) && correlated(X)
}

## Natural log Bayes factor of one shared causal variant against two
## distinct ones among p, from the overlap S = sum(a * b) of two effects
.colocalization_log_bayes_factor <- function(overlap, p) {
    if (p < 2) {
        return(rep(Inf, length(overlap))) # no two distinct variants
    }
    log(p - 1) + log(overlap) - log(pmax(1 - overlap, 0))
}

## The log Bayes factor for each pair of credible sets of different traits
.pairwise_colocalization <- function(sets) {
    overlap <- crossprod(sets$alpha)
    pairs <- which(upper.tri(overlap) &
                   outer(sets$trait, sets$trait, `!=`), arr.ind = TRUE)
    first <- pairs[, 1]
    second <- pairs[, 2]
    data.frame(trait.1 = sets$trait[first],
               level.1 = sets$level[first],
               trait.2 = sets$trait[second],
               level.2 = sets$level[second],
               log.bf = .colocalization_log_bayes_factor(overlap[pairs],
                                                         nrow(sets$alpha)))
}

## "single" or "multi" for each of m traits, given the traits that have a
## credible set and those that share a causal variant with another trait
.choose_fit_per_trait <- function(m, with.set, sharing) {
    traits <- seq_len(m)
    use.multi <- traits %in% sharing |
        (!(traits %in% with.set) & length(sharing) > 0)
    ifelse(use.multi, "multi", "single")
}
