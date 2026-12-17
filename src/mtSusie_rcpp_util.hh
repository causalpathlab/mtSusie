#ifndef MTSUSIE_RCPP_UTIL_HH_
#define MTSUSIE_RCPP_UTIL_HH_

// q in (0, 1) and pi0 in [0, 1), checked in Scalar precision, where values
// near the ends round to 0 or 1
inline bool
valid_priors(const double trait_prior, const double null_prior)
{
    const Scalar q = static_cast<Scalar>(trait_prior);
    const Scalar pi0 = static_cast<Scalar>(null_prior);
    return q > 0 && q < 1 && pi0 >= 0 && pi0 < 1;
}

// Relative change of the score below tol, after min_iter iterations
inline bool
has_converged(const std::vector<Scalar> &score,
              const Index iter,
              const Index min_iter,
              const Scalar tol)
{
    if (iter <= min_iter || score.size() < 2) {
        return false;
    }
    const Scalar curr = score.back(), prev = score[score.size() - 2];
    return std::abs(prev - curr) / (std::abs(curr) + 1e-8) < tol;
}

inline bool
user_interrupted(const Index iter)
{
    try {
        Rcpp::checkUserInterrupt();
    } catch (Rcpp::internal::InterruptedException &e) {
        // through R, so that a warning turned into an error unwinds the stack
        const Rcpp::Function warning("warning", R_BaseEnv);
        warning("interrupted at iteration " + std::to_string(iter + 1) +
                    ": the fit is unfinished",
                Rcpp::_["call."] = false);
        return true;
    }
    return false;
}

inline Scalar
pip_cutoff_or_default(const Rcpp::Nullable<double> &min_pip_cutoff,
                      const Index p)
{
    return min_pip_cutoff.isNotNull() ? Rcpp::as<Scalar>(min_pip_cutoff) :
                                        (1. / static_cast<Scalar>(p));
}

//' Export the model to an Rcpp::List
//' @param model susie regression model
//' @param full_stat add the per-level p x m statistics
inline Rcpp::List
mt_susie_output(const shared_regression_t &model, const bool full_stat)
{
    Rcpp::List ret =
        Rcpp::List::create(Rcpp::_["alpha.p"] = model.shared_pip_pl,
                           Rcpp::_["alpha.m"] = model.shared_pip_lm,
                           Rcpp::_["resid.var"] = model.residvar_m,
                           Rcpp::_["prior.var"] = model.prior_var,
                           Rcpp::_["trait.prior"] = model.trait_prior,
                           Rcpp::_["null.prior"] = model.null_prior,
                           Rcpp::_["n"] = model.n,
                           Rcpp::_["m"] = model.m,
                           Rcpp::_["p"] = model.p,
                           Rcpp::_["L"] = model.lvl);
    if (full_stat) {
        ret["gamma"] = model.collect(&effect_level_t::gamma);
        ret["mu"] = model.collect(&effect_level_t::mean);
        ret["var"] = model.collect(&effect_level_t::var);
        ret["lbf"] = model.collect(&effect_level_t::lbf);
        ret["z"] = model.collect(&effect_level_t::z);
    }
    return ret;
}

//' Credible sets per level, on alpha_l / sum_j alpha_lj
//' @param model susie regression model
//' @param coverage targeted coverage
//' @param pip_cutoff smallest normalized alpha to report
//'
//' Every row is a (variant, trait, level). `level.prob` is the probability
//' that the level carries an effect at all, sum_j alpha_lj, so that levels
//' absorbed by the null can be filtered out.
inline Rcpp::List
mt_susie_credible_sets(shared_regression_t &model,
                       const Scalar coverage,
                       const Scalar pip_cutoff,
                       const Scalar v0 = 1e-8)
{
    using svec = std::vector<Scalar>;
    using ivec = std::vector<Index>;
    svec mean_list, sd_list, lbf_list, alpha_list, z_list;
    svec lfsr_list, gamma_list, level_prob_list;
    ivec variants, traits, levels;

    calibrate_lfsr(model, v0);

    for (Index l = 0; l < model.lvl; ++l) {
        const Scalar level_prob = model.shared_pip_pl.col(l).sum();
        if (!(level_prob > 0)) {
            continue;
        }
        const std::vector<Scalar> alpha =
            std_vector(model.shared_pip_pl.col(l) / level_prob);
        const std::vector<Index> order = std_argsort_descending(alpha);
        const effect_level_t &e = model.effects.at(l);

        Scalar cum = 0;
        for (Index i = 0; i < model.p; ++i) {
            const Index j = order.at(i);
            if (alpha.at(j) < pip_cutoff)
                break;
            cum += alpha.at(j);
            const Scalar alpha_j = model.shared_pip_pl(j, l);
            for (Index t = 0; t < model.m; ++t) {
                variants.emplace_back(j + 1); // 1-based
                traits.emplace_back(t + 1);   // 1-based
                levels.emplace_back(l + 1);   // 1-based
                alpha_list.emplace_back(alpha_j * e.gamma(j, t));
                gamma_list.emplace_back(e.gamma(j, t));
                level_prob_list.emplace_back(level_prob);
                mean_list.emplace_back(e.mean(j, t));
                sd_list.emplace_back(std::sqrt(e.var(j, t)));
                lbf_list.emplace_back(e.lbf(j, t));
                z_list.emplace_back(e.z(j, t));
                lfsr_list.emplace_back(model.lfsr_lm(l, t));
            }
            if (cum > coverage)
                break;
        }
    }

    return Rcpp::List::create(Rcpp::_["variant"] = variants,
                              Rcpp::_["trait"] = traits,
                              Rcpp::_["level"] = levels,
                              Rcpp::_["alpha"] = alpha_list,
                              Rcpp::_["gamma"] = gamma_list,
                              Rcpp::_["level.prob"] = level_prob_list,
                              Rcpp::_["mean"] = mean_list,
                              Rcpp::_["sd"] = sd_list,
                              Rcpp::_["lbf"] = lbf_list,
                              Rcpp::_["z"] = z_list,
                              Rcpp::_["lfsr"] = lfsr_list);
}

#endif
