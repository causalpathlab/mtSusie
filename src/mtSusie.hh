// [[Rcpp::plugins(cpp14)]]
#include <Rcpp.h>

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

#include "util.hh"

#ifndef MT_SUSIE_HH_
#define MT_SUSIE_HH_

using Scalar = float;
using Index = Eigen::Index;
using Mat = Eigen::Matrix<Scalar, Eigen::Dynamic, Eigen::Dynamic>;

#include "mtSusie_util.hh"
#include "mtSusie_mt_bf.hh"
#include "mtSusie_shared_effect.hh"
#include "mtSusie_regression.hh"
#include "mtSusie_rcpp_util.hh"

#endif
