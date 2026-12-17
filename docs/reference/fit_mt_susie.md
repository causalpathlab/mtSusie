# Estimate a multi-trait Sum of Single Effect regression model

Estimate a multi-trait Sum of Single Effect regression model

## Usage

``` r
fit_mt_susie(
  x,
  y,
  levels = 15L,
  max_iter = 100L,
  min_iter = 1L,
  coverage = 0.9,
  tol = 1e-04,
  prior_var = 0.1,
  trait_prior = 0.5,
  null_prior = 0.5,
  min_pip_cutoff = NULL,
  full_stat = TRUE,
  local_residual = FALSE,
  update_prior = FALSE,
  update_trait_prior = FALSE,
  verbose = TRUE
)
```

## Arguments

- x:

  design matrix

- y:

  output matrix

- levels:

  number of "single" effects

- max_iter:

  maximum iterations

- min_iter:

  minimum iterations

- tol:

  tolerance

- prior_var:

  prior variance; used only when `update_prior` is false

- trait_prior:

  prior probability `q` that an effect acts on a trait

- null_prior:

  prior probability that an effect is absent

- min_pip_cutoff:

  minimum PIP cutoff in building credible sets

- full_stat:

  keep full statistics

- local_residual:

  locally calculate residuals

- update_prior:

  choose each level's prior variance by empirical Bayes; 0 means the
  level has no effect

- update_trait_prior:

  estimate `q` by empirical Bayes

- verbose:

  log every iteration

## Value

a list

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

  prior probability `q` that an effect acts on a trait (estimated if
  requested)

- null.prior:

  prior probability that a level carries no effect

- n, m, p, L:

  numbers of samples, traits, variants and levels

- gamma, mu, var, lbf, z:

  only with full statistics: lists of `p x m` matrices per level, the
  trait probabilities given the variant, the posterior mean and variance
  given inclusion, the per-trait log Bayes factors and the z-scores

- cs:

  credible sets (use
  [`data.table::setDT`](https://rdrr.io/pkg/data.table/man/setDT.html)
  to assemble), described below

- score:

  expected log-likelihood at each iteration

- fitted:

  `n x m` fitted values

- residuals:

  `n x m` residuals

In `cs`, each row is a (variant, trait, level):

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
