# Changelog

## mtSusie 0.2.0

### Model

- Each effect now selects its traits in closed form. Given the variable,
  trait indicators are iid Bernoulli(`trait.prior`) conditioned on at
  least one trait being affected, and the multi-trait Bayes factor,
  posterior inclusion `alpha` and per-trait `gamma` are computed
  exactly. This replaces the iterative trait selection, whose Bayes
  factor did not vanish under no signal.
- `null.prior` puts prior mass on an effect being absent.
- `update.trait.prior` re-estimates `trait.prior` by empirical Bayes
  under the conditioned prior.
- `update.prior` now chooses each level’s prior variance by maximizing
  that level’s marginal likelihood, with 0 when no effect fits better.
  The previous damped moment update could take hundreds of iterations to
  settle. A level with prior variance 0 has no effect: its `alpha.p` is
  0 and it has no credible set.

### Output

- `lfsr` is the local false sign rate of each level’s effect on each
  trait, with the sign probabilities pooled over variants before taking
  the smaller tail.
- Credible sets report `alpha`, `gamma` and `level.prob` per variant and
  trait; `log.odds` is gone.
- Fits return `trait.prior` and `null.prior`; full output adds `gamma`.

### Interface

- [`mt_susie()`](https://causalpathlab.github.io/mtSusie/reference/mt_susie.md)
  gains `trait.prior`, `null.prior` and `update.trait.prior`;
  [`mt_susie_inter()`](https://causalpathlab.github.io/mtSusie/reference/mt_susie_inter.md)
  gains `trait.prior` and `null.prior` and now passes `update.prior`
  through.
- [`susie_cs()`](https://causalpathlab.github.io/mtSusie/reference/susie_cs.md)
  uses `null.prior = 0`.
- Missing values in `X` and `W` count as zero; empty `X`, `W` or `Y` is
  an error.

### Fixes

- Interaction levels are indexed correctly, and `local.residual` takes
  effect in interaction fits.
- The local residual variance no longer subtracts the fitted values
  twice.
- Degenerate columns and traits (zero or overflowing variance) carry no
  information instead of producing non-finite values.
