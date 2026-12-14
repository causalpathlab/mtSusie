# Fit multi-trait SuSiE with interaction effects

Fit multi-trait SuSiE with interaction effects

## Usage

``` r
mt_susie_inter(
  X,
  Y,
  W,
  L.wx = 5,
  L.x = 1,
  L.w = 1,
  max.iter = 100,
  min.iter = 5,
  tol = 1e-08,
  coverage = 0.9,
  min.pip.cutoff = NULL,
  prior.var = 0.01,
  output.full.stat = FALSE,
  local.residual = FALSE,
  update.prior = TRUE,
  trait.prior = 0.5,
  null.prior = 0.5
)
```

## Arguments

- X:

  n x p design matrix

- Y:

  n x m output matrix

- W:

  n x k interaction terms matrix

- L.wx:

  levels for each interaction W x X (default: 5)

- L.x:

  levels for X (default: 1)

- L.w:

  levels for W (default: 1)

- max.iter:

  maximum iterations (default: 100)

- min.iter:

  minimum iterations (default: 5)

- tol:

  tolerance level check convergence (default: 1e-8)

- coverage:

  targeted PIP coverage per each level (default: 0.9)

- min.pip.cutoff:

  min PIP to report (default: 1/p)

- prior.var:

  prior level variance, one value shared by all traits, so standardize
  the columns of Y; used only when `update.prior = FALSE` (default:
  1e-2)

- output.full.stat:

  output every bit of the results (default: FALSE)

- local.residual:

  calculate residual variance locally (default: FALSE)

- update.prior:

  choose each level's prior variance by empirical Bayes; a level whose
  best prior variance is 0 has no effect: its `alpha.p` is 0 and it has
  no credible set (default: TRUE)

- trait.prior:

  prior probability `q` that an effect acts on a trait (default: 0.5)

- null.prior:

  prior probability that an effect is absent (default: 0.5)

## Value

a list. The model entries describe the W x X effects; with
`K = ncol(W)`, level `K * (l - 1) + k` is the l-th effect of the
interaction with `W[, k]`.

- alpha.p:

  `p x L`: probability that level l is variant j; each column sums to
  one minus the probability of no effect

- alpha.m:

  `L x m`: probability that level l acts on trait t

- resid.var:

  `1 x m`: residual variance per trait

- prior.var:

  `1 x L`: prior variance of each level's effect; 0 for a level with no
  effect

- trait.prior:

  prior probability `q` that an effect acts on a trait

- null.prior:

  prior probability that a level carries no effect

- n, m, p, L:

  numbers of samples, traits, variants and levels

- gamma, mu, var, lbf, z:

  only with full statistics: lists of `p x m` matrices per level, the
  trait probabilities given the variant, the posterior mean and variance
  given inclusion, the per-trait log Bayes factors and the z-scores

- interaction:

  `W` column of each W x X level

- cs.wx:

  credible sets of the W x X effects, with an extra column `interaction`

- cs.x:

  credible sets of the X effects

- cs.w:

  credible sets of the W effects

- score:

  expected log-likelihood of the W x X effects at each iteration

- fitted:

  `n x m` fitted values of the W x X effects

- residuals:

  `n x m` residuals of Y after the W x X effects

In each credible-set table, a row is a (variant, trait, level):

- variant:

  variant index `[1 .. p]`

- trait:

  trait index `[1 .. m]`

- level:

  level index `[1 .. L]`

- alpha:

  probability that the level is this variant and acts on this trait

- gamma:

  probability that the trait is affected, given the variant

- level.prob:

  probability that the level carries an effect at all; filter on it to
  drop empty levels

- mean:

  posterior mean of the effect, given the variant and the trait are
  affected

- sd:

  posterior standard deviation, given the same

- lbf:

  per-trait log Bayes factor

- z:

  z-score on the partial residuals

- lfsr:

  local false sign rate of the level's effect on the trait, pooled over
  the variants in the set; signs are compared across variants, so they
  must share an allele coding, and variants in negative LD split the
  sign and raise lfsr even for a clear effect (see `mean` for each
  variant's sign)
