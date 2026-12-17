# Choose single-trait or multi-trait SuSiE for each trait by colocalization

Fits single-trait SuSiE to each trait and multi-trait SuSiE to all of
them, then reports each trait from one of the two fits. Multi-trait
SuSiE gains power when traits share causal variants and loses it when
they do not, so a trait takes the multi-trait result only if one of its
single-trait credible sets colocalizes with another trait's.

## Usage

``` r
colocalization_guided_susie(X, Y, L = 5, progress = interactive(), ...)
```

## Arguments

- X:

  n x p design matrix: the variants of one LD block. Its columns are
  centred before fitting; a constant one is left out, with `pip` 0

- Y:

  n x m output matrix. Its columns are standardized before fitting, and
  effects are reported on the original scale. In `X` and `Y`, a missing
  value is replaced by the mean of its column

- L:

  levels or expected num of independent factors, in each fit (default:
  5)

- progress:

  show a progress bar; the multi-trait fit is its second half (default:
  only in an interactive session)

- ...:

  passed on to both fits: `max.iter`, `min.iter`, `tol`, `coverage`,
  `min.pip.cutoff`, `prior.var`, `local.residual`, `update.prior`,
  `trait.prior` and `update.trait.prior`, as in
  [`mt_susie()`](https://causalpathlab.github.io/mtSusie/reference/mt_susie.md)
  and with its defaults. The last two only matter to the multi-trait fit

## Value

a list

- pip:

  `p x m`: posterior inclusion probability of each variant for each
  trait, from the fit chosen for that trait

- selected.fit:

  for each trait, the fit it was taken from: `"single"` or `"multi"`

- pip.single, pip.multi:

  `p x m`: the same from single-trait and from multi-trait SuSiE, for
  every trait

- colocalization:

  one row for each pair of single-trait credible sets of different
  traits: `trait.1`, `level.1`, `trait.2`, `level.2`, and `log.bf`, the
  natural log Bayes factor of a shared causal variant against distinct
  ones

- cs:

  credible sets of each trait from its chosen fit, with the columns
  described in
  [`mt_susie()`](https://causalpathlab.github.io/mtSusie/reference/mt_susie.md)
  and `fit`, `"single"` or `"multi"`; `level` counts within that fit.
  Not filtered by correlation. Filter on `level.prob`, at even prior
  odds in both fits, to drop levels without an effect

## Details

Take one single effect from each of two traits, with posterior
probabilities `a` and `b` over the `p` variants, and `S = sum(a * b)`.
The Bayes factor of one shared causal variant against two distinct ones
is `(p - 1) * S / (1 - S)`, with uniform priors over variants and
independent residuals. This is the comparison of H4 with H3 in coloc
(Giambartolomei et al. 2014), applied to SuSiE's effects as in Wallace
(2021). Two effects, each with a credible set, colocalize if it is above
1: at even prior odds, sharing is then the likelier of the two.

- A trait with a credible set that colocalizes with another trait's
  takes the multi-trait result.

- A trait with credible sets, none of which does, takes the single-trait
  result.

- A trait with no credible set takes the multi-trait result if any two
  traits colocalize, and the single-trait result otherwise.

The single-trait credible sets used here have 95% coverage, a smallest
absolute correlation between their variants of at least 0.5, and a
posterior probability of at least 95% that the effect exists, at even
prior odds. `coverage` only sets the credible sets in the output.

An interrupt ends the fit in progress, with a warning; the remaining
fits still run, and the results use the unfinished fit.

Limitations:

- `pip` comes from a choice between two fits, so it is not the posterior
  probability of one model.

- A trait with both a shared and a trait-specific effect takes the
  multi-trait result and can lose the trait-specific one; compare
  `pip.single`.

- Distinct causal variants in strong LD can be taken for a shared one.

- The residuals are assumed independent between traits. Regress shared
  covariates out of `X` and `Y` first.

## References

Giambartolomei et al. (2014) Bayesian test for colocalisation between
pairs of genetic association studies using summary statistics. PLoS
Genetics 10(5): e1004383.

Wallace (2021) A more accurate method for colocalisation analysis
allowing for multiple causal variants. PLoS Genetics 17(9): e1009440.
