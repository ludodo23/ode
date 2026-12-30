#pragma once

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN

#include "ode/eigen/state_codec.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

namespace ode::eigen {

struct JacobianResult {
    Eigen::MatrixXd value;
    const char* failure = nullptr;
};

template<class Problem, class State, class RHS>
JacobianResult compute_jacobian(const Problem& problem, double t, const State& y,
                                const Eigen::VectorXd& f, RHS&& rhs) {
    const Eigen::VectorXd base = StateCodec::pack(y);
    const Eigen::Index n = base.size();
    JacobianResult result;
    result.value.resize(n, n);

    if (f.size() != n) {
        result.failure = "RHS dimension mismatch";
        return result;
    }
    if (!f.allFinite()) {
        result.failure = "Non-finite RHS";
        return result;
    }

    if constexpr (requires { problem.jacobian(t, y); }) {
        auto j = problem.jacobian(t, y);
        if constexpr (std::is_convertible_v<decltype(j), double>) {
            if (n != 1) {
                result.failure = "Scalar Jacobian dimension mismatch";
                return result;
            }
            result.value(0, 0) = static_cast<double>(j);
        } else {
            if (j.rows() != n || j.cols() != n) {
                result.failure = "Jacobian dimension mismatch";
                return result;
            }
            result.value = j;
        }
    } else {
        for (Eigen::Index i = 0; i < n; ++i) {
            Eigen::VectorXd perturbed = base;
            const double eps = std::sqrt(std::numeric_limits<double>::epsilon()) *
                               std::max(1.0, std::abs(base[i]));
            perturbed[i] += eps;
            auto shifted = rhs(t, perturbed);
            if (shifted.size() != n) {
                result.failure = "RHS dimension mismatch";
                return result;
            }
            if (!shifted.allFinite()) {
                result.failure = "Non-finite RHS";
                return result;
            }
            if (n == 1) {
                result.value(0, 0) = (shifted[0] - f[0]) / eps;
            } else {
                result.value.col(i) = (shifted - f) / eps;
            }
        }
    }

    if (!result.value.allFinite()) {
        result.failure = "Non-finite Jacobian";
        return result;
    }
    return result;
}

template<class Problem, class Jacobian>
struct JacobianProblem : Problem {
    Jacobian jacobian;
};

template<class Problem, class Jacobian>
auto with_jacobian(Problem problem, Jacobian jacobian) {
    return JacobianProblem<Problem, Jacobian>{std::move(problem), std::move(jacobian)};
}

}

namespace ode {

template<class Problem, class Jacobian>
auto with_jacobian(Problem problem, Jacobian jacobian) {
    return eigen::with_jacobian(std::move(problem), std::move(jacobian));
}

}

#endif
