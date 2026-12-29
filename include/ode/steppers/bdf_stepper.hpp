#pragma once
#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN

#include "ode/eigen/jacobian.hpp"
#include "ode/eigen/weighted_max_error.hpp"
#include "ode/step_result.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>

namespace ode {

template<class Problem>
struct BDFStepper {
    using State = typename Problem::state_type;
    using Codec = eigen::StateCodec;
    using Vec = Eigen::VectorXd;
    using Error = eigen::WeightedMaxError;

    struct Dense {
        double t, h;
        State y0, y1;
        State operator()(double time) const {
            double x = (time - t) / h;
            return (1 - x) * y0 + x * y1;
        }
    };

    Eigen::MatrixXd jac, matrix;
    Eigen::FullPivLU<Eigen::MatrixXd> lu;

    static Vec pack(const State& y) { return Codec::pack(y); }
    static State unpack(const Vec& v, const State& y) { return Codec::unpack(v, y); }

    auto step(const Problem& p, double t, const State& y, double h) {
        Vec base = pack(y);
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

        if (n == 0 || !base.allFinite() || !std::isfinite(h) || h == 0) {
            set_failure("Invalid implicit input");
            return fail();
        }

        auto rhs = [&](double time, const Vec& v) -> Vec {
            return pack(p.f(time, unpack(v, y)));
        };
        auto eval_rhs = [&](double time, const Vec& v, Vec& out) {
            out = rhs(time, v);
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

        if (pending && t == pending_time) {
            previous = pending_base;
            previous_h = pending_h;
            history = true;
        } else if (pending && t != pending_start) {
            history = false;
        }
        pending = false;
        if (history && previous.size() != n) history = false;

        auto implicit = [&](double time, double dt, const Vec& current,
                            const Vec& older, double old_h, bool second, Vec& out) {
            const double r = second ? dt / old_h : 0.0;
            const double a = (1 + 2 * r) / (1 + r);
            Vec target = (1 + r) * current;
            if (second) target -= r * r / (1 + r) * older;
            out = current;

            Vec f;
            if (!eval_rhs(time, out, f)) return false;
            if (!derivative(time, out, f)) return false;

            matrix = -dt * jac;
            matrix.diagonal().array() += a;
            lu.compute(matrix);
            if (!lu.isInvertible()) return set_failure("Singular linear factorization");

            for (int i = 0; i < 20; ++i) {
                Vec rhs_value;
                if (!eval_rhs(time, out, rhs_value)) return false;
                Vec residual = a * out - target - dt * rhs_value;
                if (!residual.allFinite())
                    return set_failure("Non-finite residual", false, i + 1);
                Vec correction = lu.solve(residual);
                if (!correction.allFinite())
                    return set_failure("Non-finite linear correction", false, i + 1);
                out -= correction;
                if (!out.allFinite()) return set_failure("Non-finite state", false, i + 1);
                if (correction.lpNorm<Eigen::Infinity>() <=
                    1e-12 * (1 + out.lpNorm<Eigen::Infinity>()))
                    return true;
            }
            return set_failure("Nonlinear iteration did not converge", true, 20);
        };

        const bool second = history && h / previous_h <= 2. && h / previous_h >= 0.2;
        Vec full, half, end;
        if (!implicit(t + h, h, base, previous, previous_h, second, full)) return fail();

        Vec delta;
        if (second) {
            if (!implicit(t + h, h, base, previous, previous_h, false, end)) return fail();
            delta = full - end;
        } else {
            if (!implicit(t + h / 2, h / 2, base, previous, previous_h, false, half) ||
                !implicit(t + h, h / 2, half, base, h / 2, false, end))
                return fail();
            delta = 2 * (end - full);
        }
        if (!delta.allFinite()) {
            set_failure("Non-finite error estimate");
            return fail();
        }

        pending = true;
        pending_time = t + h;
        pending_start = t;
        pending_base = base;
        pending_h = h;
        State out = unpack(full, y);
        return Result{out, {delta, base.cwiseAbs().cwiseMax(full.cwiseAbs()), true, nullptr, false, 0},
                      {t, h, y, out}};
    }

private:
    bool history = false, pending = false;
    double previous_h = 0, pending_h = 0, pending_time = 0, pending_start = 0;
    Vec previous, pending_base;
};

}

#endif
