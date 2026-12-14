#ifndef MTSUSIE_UTIL_HH_
#define MTSUSIE_UTIL_HH_

// x if finite, else 0 (non-finite entries are missing values)
template <typename T>
struct inf_zero_op {
    using Scalar = typename T::Scalar;
    Scalar operator()(const Scalar &x) const
    {
        return std::isfinite(x) ? x : Scalar(0);
    }
};

template <typename EigenVec>
std::vector<typename EigenVec::Scalar>
std_vector(const EigenVec &eigen_vec)
{
    std::vector<typename EigenVec::Scalar> ret(eigen_vec.size());
    for (Index j = 0; j < eigen_vec.size(); ++j) {
        ret[j] = eigen_vec(j);
    }
    return ret;
}

// indexes that sort data, largest first
template <typename T>
std::vector<Index>
std_argsort_descending(const std::vector<T> &data)
{
    std::vector<Index> index(data.size());
    std::iota(index.begin(), index.end(), 0);
    std::sort(index.begin(), index.end(), [&](Index lhs, Index rhs) {
        return data[lhs] > data[rhs];
    });
    return index;
}

template <typename T, typename Ret>
void
colsum_safe(const Eigen::MatrixBase<T> &X, Eigen::MatrixBase<Ret> &ret)
{
    inf_zero_op<Mat> op;
    ret.derived() = X.unaryExpr(op).colwise().sum();
}

template <typename T>
Scalar
sum_safe(const Eigen::MatrixBase<T> &X)
{
    inf_zero_op<Mat> op;
    return X.unaryExpr(op).sum();
}

// copy of X with non-finite entries (missing values) set to zero
template <typename T>
Mat
finite_or_zero(const Eigen::MatrixBase<T> &X)
{
    inf_zero_op<Mat> op;
    return X.unaryExpr(op);
}

#endif
