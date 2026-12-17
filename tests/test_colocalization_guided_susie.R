# Tests of colocalization_guided_susie() and its parts (run by R CMD check)
library(mtSusie)
ns <- asNamespace("mtSusie")

## 1. The Bayes factor equals enumeration over pairs of causal variants
log_bf <- ns$.colocalization_log_bayes_factor
set.seed(1)
for (rep in 1:50) {
    p <- sample(2:8, 1)
    bf <- matrix(exp(rnorm(2 * p, 0, 3)), p, 2) # single-variant Bayes factors
    one.variant <- mean(bf[, 1] * bf[, 2])
    pairs <- outer(bf[, 1], bf[, 2])
    two.variants <- mean(pairs[row(pairs) != col(pairs)])
    alpha <- sweep(bf, 2, colSums(bf), "/")
    stopifnot(all.equal(log_bf(sum(alpha[, 1] * alpha[, 2]), p),
                        log(one.variant / two.variants)))
}

## 2. Its limits: same variant for certain, no overlap, no information
stopifnot(log_bf(1, 10) == Inf,
          log_bf(0, 10) == -Inf,
          all.equal(log_bf(1 / 10, 10), 0),
          log_bf(1, 1) == Inf) # one variant: always shared

## 3. The choice of fit for each trait
choose <- ns$.choose_fit_per_trait
stopifnot(
    # 1 and 2 share, 3 has its own set, 4 has none: 4 follows the others
    identical(choose(4, with.set = 1:3, sharing = 1:2),
              c("multi", "multi", "single", "multi")),
    # nobody shares: single-trait throughout
    identical(choose(3, with.set = 1:2, sharing = integer()), rep("single", 3)),
    identical(choose(2, with.set = integer(), sharing = integer()), rep("single", 2)))

## 4. Simulated traits
simulate <- function(B, n = 600, seed = 1) {
    set.seed(seed)
    X <- matrix(rnorm(n * nrow(B)), n)
    Y <- X %*% B + matrix(rnorm(n * ncol(B)), n)
    list(X = scale(X), Y = scale(Y))
}
p <- 40L
shared <- matrix(0, p, 3); shared[7, ] <- 0.4
specific <- matrix(0, p, 3); specific[cbind(c(5, 15, 25), 1:3)] <- 0.4
mixed <- matrix(0, p, 3); mixed[7, 1:2] <- 0.4; mixed[25, 3] <- 0.4

fit <- function(B, ...) {
    d <- simulate(B)
    colocalization_guided_susie(d$X, d$Y, L = 3, ...)
}
a <- fit(shared); b <- fit(specific); c <- fit(mixed)
null <- fit(matrix(0, p, 3)); one <- fit(shared[, 1, drop = FALSE])
stopifnot(all(a$selected.fit == "multi"),
          all(b$selected.fit == "single"),
          identical(c$selected.fit, c("multi", "multi", "single")),
          all(null$selected.fit == "single"),
          one$selected.fit == "single", nrow(one$colocalization) == 0)
stopifnot(all(a$pip[7, ] > 0.9), all(b$pip[cbind(c(5, 15, 25), 1:3)] > 0.9),
          all(c$pip[cbind(c(7, 7, 25), 1:3)] > 0.9), max(null$pip) < 0.9)

## 5. Each trait's results are exactly those of the fit it was given
for (x in list(a, b, c, null, one)) {
    single <- x$selected.fit == "single"
    stopifnot(identical(dim(x$pip), c(p, length(x$selected.fit))),
              identical(x$pip[, single], x$pip.single[, single]),
              identical(x$pip[, !single], x$pip.multi[, !single]),
              all(x$pip >= 0 & x$pip <= 1),
              all(x$cs$fit == x$selected.fit[x$cs$trait]))
}

## Two fits' PIPs agree to within 1e-3. The limit is absolute, because
## all.equal() is relative to the PIPs that differ, which can all be near zero.
same_pip <- function(x, y) {
    identical(dim(x), dim(y)) && max(abs(x - y)) < 1e-3
}

## 6. Reordering the traits only reorders the answer
d <- simulate(mixed)
perm <- c(3, 1, 2)
e <- colocalization_guided_susie(d$X, d$Y[, perm], L = 3)
stopifnot(identical(e$selected.fit, c$selected.fit[perm]),
          same_pip(e$pip, c$pip[, perm]))

## 7. Credible sets: a set needs evidence of an effect, and correlated variants
credible_sets <- function(alpha, lbf, X) {
    ns$.single_trait_credible_sets(list(list(alpha = cbind(alpha), lbf = cbind(lbf))), X)
}
set.seed(2)
tight <- scale(matrix(rnorm(600), 600, p) + 0.4 * matrix(rnorm(600 * p), 600))
loose <- simulate(shared)$X
flat <- rep(1 / p, p)
stopifnot(min(abs(cor(tight))) > 0.5,
          length(credible_sets(flat, rep(0, p), tight)$trait) == 0,  # no evidence
          length(credible_sets(flat, rep(10, p), tight)$trait) == 1,
          length(credible_sets(flat, rep(10, p), loose)$trait) == 0) # not correlated
# the whole set is checked, however large: 100 variants in LD, then 50 that are not
wide <- cbind(tight, tight, tight[, 1:20], matrix(rnorm(600 * 50), 600))
stopifnot(length(credible_sets(rep(1 / 150, 150), rep(10, 150), wide)$trait) == 0)

## 8. Traits without any effect in tight LD do not move to the multi-trait fit
moved <- sapply(1:20, function(seed) {
    set.seed(seed)
    Y0 <- matrix(rnorm(600 * 4), 600)
    any(colocalization_guided_susie(tight, Y0, L = 3)$selected.fit == "multi")
})
stopifnot(sum(moved) <= 1)

## 9. The answer does not depend on the columns' means
d <- simulate(specific)
h <- colocalization_guided_susie(d$X + 2, d$Y + 3, L = 3)
stopifnot(identical(h$selected.fit, b$selected.fit),
          same_pip(h$pip, b$pip))

## 10. Probabilities never exceed one, despite single-precision rounding
top <- sapply(c(40, 53, 85, 201, 309, 328), function(seed) {
    set.seed(seed)
    p1 <- sample(1:30, 1)
    n1 <- sample(200:800, 1)
    X1 <- scale(matrix(rnorm(n1 * p1), n1))
    Y1 <- scale(X1[, 1, drop = FALSE] * runif(1, 0.2, 1.5) + rnorm(n1))
    max(colocalization_guided_susie(X1, Y1, L = 2)$pip)
})
stopifnot(top <= 1)

## 11. Constant columns and missing genotypes are handled
d <- simulate(mixed)
d$X[, 1] <- 0; d$X[3, 2] <- NA
f <- colocalization_guided_susie(d$X, d$Y, L = 3)
stopifnot(all(is.finite(f$pip)), all(f$pip[1, ] < 0.1))

## 12. The fits are silent, and the progress bar is optional
d <- simulate(specific)
shown <- function(progress) {
    log <- file()
    sink(log, type = "message")
    on.exit({ sink(type = "message"); close(log) })
    colocalization_guided_susie(d$X, d$Y, L = 2, progress = progress)
    readLines(log, warn = FALSE)
}
stopifnot(length(shown(FALSE)) == 0, any(grepl("100%", shown(TRUE))))

## 13. Mismatched inputs stop with an error
stopifnot(inherits(try(colocalization_guided_susie(d$X[-1, ], d$Y), silent = TRUE),
                   "try-error"))

## 14. Rescaling a trait only rescales its effects
d <- simulate(mixed)
unit <- c(1e-3, 1, 1e4)
g <- colocalization_guided_susie(d$X, sweep(d$Y, 2, unit, "*"), L = 3)
stopifnot(identical(g$selected.fit, c$selected.fit),
          same_pip(g$pip, c$pip),
          all.equal(g$cs$mean / unit[g$cs$trait], c$cs$mean, tolerance = 1e-3),
          all.equal(g$cs$sd / unit[g$cs$trait], c$cs$sd, tolerance = 1e-3))

## 15. Identical variants say nothing about which is causal: no sharing
set.seed(3)
x <- rnorm(600)
twins <- matrix(x, 600, 20)
u <- colocalization_guided_susie(twins, 0.4 * x + matrix(rnorm(1200), 600), L = 1)
stopifnot(nrow(u$colocalization) == 1, abs(u$colocalization$log.bf) < 1e-4,
          all(u$selected.fit == "single"))

## 16. Constant variants change nothing, wherever they are
columns <- c(41:60, 1:p, 61:200)
padded <- cbind(d$X, matrix(0.1, 600, 160))[, columns]
v <- colocalization_guided_susie(padded, d$Y, L = 3)
real <- columns <= p
stopifnot(identical(v$pip[real, ], c$pip), all(v$pip[!real, ] == 0),
          identical(v$colocalization, c$colocalization),
          identical(v$cs$variant, c$cs$variant + 20L))

## 17. A constant column stays constant when some of its values are missing
holey <- rep(0.1, 600)
holey[1:3] <- NA
w <- colocalization_guided_susie(cbind(d$X, holey), cbind(d$Y, holey), L = 3)
m <- ncol(d$Y)
stopifnot(all(w$pip[p + 1, ] == 0), all(w$pip.single[, m + 1] == 0),
          all(ns$.centre_columns(cbind(holey)) == 0),
          identical(unname(w$pip.single[1:p, 1:m]), unname(c$pip.single)))

## 18. Missing trait values do not shrink the effects or their deviations
set.seed(4)
X1 <- matrix(rnorm(4000 * 10), 4000)
y <- 0.5 * X1[, 3] + rnorm(4000)
half <- replace(y, sample(4000, 2000), NA)
effect <- function(X, y) {
    cs <- colocalization_guided_susie(X, cbind(y), L = 1)$cs
    unlist(cs[cs$variant == 3, c("mean", "sd")])
}
kept <- !is.na(half)
stopifnot(abs(effect(X1, half) / effect(X1[kept, ], half[kept]) - 1) < 0.1)

## 19. level.prob tells noise from effects, as in a fit with a null prior
## (up to the residual variance, which the two fits estimate separately)
set.seed(5)
Y1 <- cbind(X1[, 3] * 0.5, 0)[1:600, ] + rnorm(1200)
X1 <- X1[1:600, ]
k <- colocalization_guided_susie(X1, Y1, L = 1, update.prior = FALSE)
stopifnot(k$selected.fit == "single")
for (tt in 1:2) {
    y <- scale(Y1[, tt]) * sqrt(600 / 599)
    direct <- mt_susie(scale(X1, scale = FALSE), y, L = 1,
                       update.prior = FALSE, null.prior = 0.5, verbose = FALSE)
    stopifnot(all.equal(unique(k$cs$level.prob[k$cs$trait == tt]),
                        sum(direct$alpha.p), tolerance = 1e-2))
}
stopifnot(k$cs$level.prob[k$cs$trait == 1] > 0.95,
          k$cs$level.prob[k$cs$trait == 2] < 0.95)
cat("all passed\n")
