#pragma once

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN

#include "ode/eigen/jacobian.hpp"
#include "ode/eigen/state_codec.hpp"
#include "ode/eigen/weighted_max_error.hpp"
#include "ode/step_result.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <utility>

namespace ode {

template<class Problem>
struct RosenbrockStepper {
    using State = typename Problem::state_type;
    using Codec = eigen::StateCodec;
    using Vec = Eigen::VectorXd;
    using Error = eigen::WeightedMaxError;

    struct Dense {
        double t, h;
        State y0, y1;

        State operator()(double time) const {
            const double x = (time - t) / h;
            return (1.0 - x) * y0 + x * y1;
        }
    };

    Eigen::MatrixXd jac, matrix;
    Eigen::FullPivLU<Eigen::MatrixXd> lu;

    static Vec pack(const State& y) { return Codec::pack(y); }
    static State unpack(const Vec& v, const State& y) { return Codec::unpack(v, y); }

    auto step(const Problem& p, double t, const State& y, double h) {
        Codec::pack_into(y, base);
        const Eigen::Index n = base.size();
        using Result = AdaptiveStepResult<State, Dense, Error>;
        const char* failure_message = nullptr;
        bool failure_retryable = false;
        int failure_iterations = 0;

        auto fail = [&]() {
            return Result{y, {Vec::Zero(n), base.cwiseAbs(), false,
                              failure_message != nullptr ? failure_message : "Implicit solve failed",
                              failure_retryable, failure_iterations},
                          {t, h, y, y}};
        };
        auto set_failure = [&](const char* message, bool retryable = false, int iterations = 0) {
            failure_message = message;
            failure_retryable = retryable;
            failure_iterations = iterations;
            return false;
        };

        if (n == 0 || !base.allFinite() || !std::isfinite(h) || h == 0.0) {
            set_failure("Invalid implicit input");
            return fail();
        }

        auto rhs = [&](double time, const Vec& v) -> Vec {
            return pack(p.f(time, unpack(v, y)));
        };
        auto eval_rhs = [&](double time, const Vec& v, Vec& out) {
            State value = p.f(time, unpack(v, y));
            Codec::pack_into(value, out);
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

        const double eps = std::copysign(
            std::sqrt(std::numeric_limits<double>::epsilon()) * std::max(1.0, std::abs(t)), h);
        if (t + eps == t) {
            set_failure("Time derivative underflow");
            return fail();
        }
        if (!eval_rhs(t + eps, base, f_time)) return fail();
        ft = (f_time - f0) / eps;
        if (!ft.allFinite()) {
            set_failure("Non-finite time derivative");
            return fail();
        }

        constexpr double gamma = 1.0 - 0.7071067811865475244;
        matrix = -gamma * h * jac;
        matrix.diagonal().array() += 1.0;
        lu.compute(matrix);
        if (!lu.isInvertible()) {
            set_failure("Singular linear factorization");
            return fail();
        }

        k1 = lu.solve(h * f0 + gamma * h * h * ft);
        if (!k1.allFinite()) {
            set_failure("Non-finite linear correction");
            return fail();
        }

        if (!eval_rhs(t + h, base + k1, f_end)) return fail();
        k2 = lu.solve(h * f_end - 2.0 * gamma * h * jac * k1 - gamma * h * h * ft);
        if (!k2.allFinite()) {
            set_failure("Non-finite linear correction");
            return fail();
        }

        end = base + 0.5 * (k1 + k2);
        delta = 0.5 * (k2 - k1);
        if (!end.allFinite() || !delta.allFinite()) {
            set_failure("Non-finite state");
            return fail();
        }

        State out = unpack(end, y);
        return Result{out, {delta, base.cwiseAbs().cwiseMax(end.cwiseAbs()), true, nullptr, false, 0},
                      {t, h, y, out}};
    }

    Vec base, f0, f_time, ft, k1, k2, f_end, end, delta;
};

}

#endif
