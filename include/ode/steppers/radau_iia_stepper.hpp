#pragma once

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN

#include "ode/eigen/jacobian.hpp"
#include "ode/eigen/weighted_max_error.hpp"
#include "ode/step_result.hpp"
#include <Eigen/Dense>
#include <array>
#include <algorithm>
#include <utility>
#include <type_traits>
#include <cmath>
#include <limits>

namespace ode {

template<class Problem>
struct RadauIIAStepper {
    using State = typename Problem::state_type;
    using Vec = Eigen::VectorXd;
    static constexpr double s = 2.4494897427831780982;
    static constexpr double c[3] = {(4 - s) / 10, (4 + s) / 10, 1};
    static constexpr double a[3][3] = {
        {(88 - 7 * s) / 360, (296 - 169 * s) / 1800, (-2 + 3 * s) / 225},
        {(296 + 169 * s) / 1800, (88 + 7 * s) / 360, (-2 - 3 * s) / 225},
        {(16 - s) / 36, (16 + s) / 36, 1. / 9}
    };

    static Vec pack(const State& y) { return eigen::StateCodec::pack(y); }
    template<class S>
    static S unpack(const Vec& v, const S& prototype) {
        return eigen::StateCodec::unpack(v, prototype);
    }

    struct Segment {
        double t, h;
        State y;
        std::array<State, 3> k;
        State operator()(double time) const {
            double x = (time - t) / h;
            State out = y;
            for (int i = 0; i < 3; ++i) {
                int j = (i + 1) % 3, l = (i + 2) % 3;
                double w = (x * x * x / 3 - (c[j] + c[l]) * x * x / 2 + c[j] * c[l] * x) /
                           ((c[i] - c[j]) * (c[i] - c[l]));
                out = out + (h * w) * k[i];
            }
            return out;
        }
    };

    struct Dense {
        Segment segment;
        State operator()(double t) const { return segment(t); }
    };

    using Error = eigen::WeightedMaxError;
    Eigen::MatrixXd matrix, jac, error_matrix;
    Eigen::FullPivLU<Eigen::MatrixXd> lu, error_lu;
    Vec z, residual, stage_rhs;

    auto step(const Problem& p, double t, const State& y, double h) {
        Segment seg{t, h, y, {y, y, y}};
        eigen::StateCodec::pack_into(y, base);
        const Eigen::Index n = base.size();
        using Result = AdaptiveStepResult<State, Dense, Error>;
        const char* failure_message = nullptr;
        bool failure_retryable = false;
        int failure_iterations = 0;

        auto fail = [&]() {
            return Result{y, {Vec::Zero(n), base.cwiseAbs(), false,
                              failure_message != nullptr ? failure_message : "Implicit solve failed",
                              failure_retryable, failure_iterations},
                          {seg}};
        };
        auto set_failure = [&](const char* message, bool retryable = false, int iterations = 0) {
            failure_message = message;
            failure_retryable = retryable;
            failure_iterations = iterations;
            return false;
        };

        if (n == 0 || !base.allFinite() || !std::isfinite(h) || h == 0) {
            set_failure("Invalid implicit input");
            return fail();
        }

        auto rhs = [&](double time, const Vec& v) -> Vec {
            return pack(p.f(time, unpack(v, y)));
        };
        auto eval_rhs = [&](double time, const Vec& v, Vec& out) {
            State value = p.f(time, unpack(v, y));
            eigen::StateCodec::pack_into(value, out);
            if (out.size() != n) return set_failure("RHS dimension mismatch");
            if (!out.allFinite()) return set_failure("Non-finite RHS");
            return true;
        };
        auto derivative = [&](double time, const Vec& v, const Vec& f) {
            auto result = eigen::compute_jacobian(p, time, unpack(v, y), f, rhs);
            if (result.failure != nullptr) return set_failure(result.failure);
            jac = std::move(result.value);
            return true;
        };

        if (!eval_rhs(t, base, f0)) return fail();
        if (!derivative(t, base, f0)) return fail();

        jac.resize(n, n);
        matrix.setIdentity(3 * n, 3 * n);
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                matrix.block(i * n, j * n, n, n) -= h * a[i][j] * jac;
        lu.compute(matrix);
        if (!lu.isInvertible()) {
            set_failure("Singular linear factorization");
            return fail();
        }

        z.setZero(3 * n);
        residual.resize(3 * n);
        stage_rhs.resize(3 * n);
        bool converged = false;
        for (int iter = 0; iter < 16; ++iter) {
            for (int j = 0; j < 3; ++j) {
                if (!eval_rhs(t + c[j] * h, base + z.segment(j * n, n), stage_value))
                    return fail();
                stage_rhs.segment(j * n, n) = stage_value;
            }
            for (int i = 0; i < 3; ++i) {
                sum.setZero(n);
                for (int j = 0; j < 3; ++j)
                    sum += a[i][j] * stage_rhs.segment(j * n, n);
                residual.segment(i * n, n) = z.segment(i * n, n) - h * sum;
            }
            if (!residual.allFinite()) {
                set_failure("Non-finite residual", false, iter + 1);
                return fail();
            }
            correction = lu.solve(residual);
            if (!correction.allFinite()) {
                set_failure("Non-finite linear correction", false, iter + 1);
                return fail();
            }
            z -= correction;
            if (!z.allFinite()) {
                set_failure("Non-finite state", false, iter + 1);
                return fail();
            }
            if (correction.lpNorm<Eigen::Infinity>() <=
                1e-12 * (1 + z.lpNorm<Eigen::Infinity>())) {
                converged = true;
                break;
            }
        }
        if (!converged) {
            set_failure("Nonlinear iteration did not converge", true, 16);
            return fail();
        }

        for (int i = 0; i < 3; ++i) {
            if (!eval_rhs(t + c[i] * h, base + z.segment(i * n, n), stage_value))
                return fail();
            seg.k[i] = unpack(stage_value, y);
        }
        end = base + z.tail(n);
        constexpr double mu = 3.637834252744496;
        defect = f0 + ((((-13 - 7 * s) / 3) * z.segment(0, n) +
                        ((-13 + 7 * s) / 3) * z.segment(n, n) -
                        z.segment(2 * n, n) / 3) / h);
        error_matrix = -jac;
        error_matrix.diagonal().array() += mu / h;
        error_lu.compute(error_matrix);
        if (!error_lu.isInvertible()) {
            set_failure("Singular linear factorization");
            return fail();
        }
        delta = error_lu.solve(defect);
        if (!delta.allFinite() || !end.allFinite()) {
            set_failure("Non-finite error estimate");
            return fail();
        }
        return Result{unpack(end, y), {delta, base.cwiseAbs().cwiseMax(end.cwiseAbs()), true, nullptr, false, 0},
                      {seg}};
    }

    Vec base, f0, stage_value, sum, correction, end, defect, delta;
};

template<class Problem, class Jacobian>
using RadauJacobianProblem = eigen::JacobianProblem<Problem, Jacobian>;

template<class Problem, class Jacobian>
auto with_radau_jacobian(Problem problem, Jacobian jacobian) {
    return eigen::with_jacobian(std::move(problem), std::move(jacobian));
}

}

#endif
