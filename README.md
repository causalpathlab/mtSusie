# Multi-trait Sum of Single Effects regression

<!-- badges: start -->
[![check](https://github.com/causalpathlab/mtSusie/actions/workflows/check.yaml/badge.svg?branch=main)](https://github.com/causalpathlab/mtSusie/actions/workflows/check.yaml)
<!-- badges: end -->

`mtSusie` is an R package for fine-mapping several traits at once. It extends
the Sum of Single Effects (SuSiE) model to identify causal variants, and to
distinguish the effects that traits share from those specific to one trait.

The method is still under active development and testing. It needs
individual-level data. For single-trait fine-mapping, or for summary
statistics, see the original
[`susieR`](https://github.com/stephenslab/susieR) package.

## Installation

`mtSusie` is installed from GitHub and compiled on your computer, so you need a
C++ compiler as well as [R](https://cran.r-project.org/):

- **Windows**: install the version of
  [Rtools](https://cran.r-project.org/bin/windows/Rtools/) that matches your R.
- **macOS**: run `xcode-select --install` in a terminal.
- **Linux**: install the compilers and the R headers, for example with
  `sudo apt install build-essential r-base-dev` on Ubuntu or Debian.

Then, in R:

```r
install.packages("remotes")
remotes::install_github("causalpathlab/mtSusie")
```

This also installs the R packages that `mtSusie` needs, `Rcpp` and `RcppEigen`.
To install a [released version](https://github.com/causalpathlab/mtSusie/releases)
instead of the latest one, add its tag:

```r
remotes::install_github("causalpathlab/mtSusie@v0.2.1")
```

To change the code, clone the repository and install from your copy instead:

```sh
git clone https://github.com/causalpathlab/mtSusie.git
```

Then, in R, from the folder that contains `mtSusie`:

```r
remotes::install_local("mtSusie")
```

## Quick start

The input is a matrix `X` of genotypes (individuals by variants) and a matrix
`Y` of traits (the same individuals by traits). Here, traits 1 and 2 share a
causal variant, and trait 3 has its own:

```r
library(mtSusie)
set.seed(1)

n <- 600 # individuals
p <- 40  # variants
X <- matrix(rnorm(n * p), n, p)
Y <- matrix(rnorm(n * 3), n, 3)
Y[, 1:2] <- Y[, 1:2] + 0.4 * X[, 7] # shared by traits 1 and 2
Y[, 3] <- Y[, 3] + 0.4 * X[, 25]    # specific to trait 3

fit <- colocalization_guided_susie(X, Y)

fit$selected.fit                                # the fit chosen for each trait
which(fit$pip > 0.9, arr.ind = TRUE)            # variants (row) likely causal for a trait (col)
subset(fit$cs, level.prob > 0.95 & gamma > 0.5) # credible sets and the traits they affect
```

In `fit$cs`, `level.prob` is the probability that a credible set carries an
effect at all, and `gamma` the probability that the trait is affected, given the
variant. `?mt_susie` describes the other columns.

`L` (default 5) is the largest number of effects that each fit can find. The
multi-trait fit shares its `L` effects among all the traits, so set `L` to at
least the number of distinct causal variants that you expect across them. A trait
reported from the multi-trait fit can lose its own effects, especially if `L` is
too small. To check, compare `fit$pip` with `fit$pip.single`, the result of the
single-trait fits.

## Which function to use

| Function | Purpose |
|:---------|:--------|
| [`colocalization_guided_susie()`](https://causalpathlab.github.io/mtSusie/reference/colocalization_guided_susie.html) | Fits single-trait and multi-trait SuSiE, and reports each trait from the multi-trait fit only if colocalization supports it. Use it if you do not know whether the traits share causal variants. |
| [`mt_susie()`](https://causalpathlab.github.io/mtSusie/reference/mt_susie.html) | Multi-trait SuSiE for all the traits together. |
| [`mt_susie_inter()`](https://causalpathlab.github.io/mtSusie/reference/mt_susie_inter.html) | Multi-trait SuSiE with interactions between the variants and other variables, such as the environment. |
| [`susie_cs()`](https://causalpathlab.github.io/mtSusie/reference/susie_cs.html) | Credible sets from single-trait SuSiE, one fit per trait. |

`colocalization_guided_susie()` centres the variants and standardizes the traits
itself. The other functions do not, and their models have no intercept, so
standardize the columns of `X` and `Y` first, for example with `scale()`. For
`mt_susie_inter()`, also standardize `W`, the matrix of interacting variables;
if you do not, the function can report interactions that do not exist.

## Documentation

- [Multi-trait SuSiE](https://causalpathlab.github.io/mtSusie/articles/mtSusie.html),
  a worked example of `mt_susie()`
- [Reference](https://causalpathlab.github.io/mtSusie/reference/) for every
  function; in R, see for example `?mt_susie`
- [Changes in each version](https://causalpathlab.github.io/mtSusie/news/)

## Help

Please report problems and ask questions in the
[GitHub issues](https://github.com/causalpathlab/mtSusie/issues).
