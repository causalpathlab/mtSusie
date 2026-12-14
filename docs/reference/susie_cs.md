# Consolidate SuSiE credible sets across all output variables

Consolidate SuSiE credible sets across all output variables

## Usage

``` r
susie_cs(
  X,
  Y,
  L = 5,
  max.iter = 100,
  min.iter = 5,
  tol = 1e-08,
  coverage = 0.9,
  min.pip.cutoff = NULL,
  prior.var = 0.01,
  output.full.stat = FALSE,
  local.residual = FALSE,
  update.prior = TRUE,
  null.prior = 0
)
```

## Arguments

- X:

  n x p design matrix

- Y:

  n x m output matrix

- L:

  levels or expected num of independent factors (default: 5)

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

- null.prior:

  prior probability that a level carries no effect (default: 0, classic
  SuSiE)

## Value

the credible sets of univariate SuSiE fits, one per column of Y,
concatenated (use
[`data.table::setDT`](https://rdrr.io/pkg/data.table/man/setDT.html) to
assemble):

- variant:

  variant index `[1 .. p]`

- trait:

  column of Y the set was fitted to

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
