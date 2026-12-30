#pragma once
#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN

#include "ode/eigen/jacobian.hpp"
#include "ode/eigen/weighted_max_error.hpp"
#include "ode/step_result.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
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

        if (n == 0 || !base.allFinite() || !std::isfinite(h) || h == 0) {
            set_failure("Invalid implicit input");
            return fail();
        }

        auto same_vector = [](const Vec& a, const Vec& b) {
            return a.size() == b.size() && (a.array() == b.array()).all();
        };
        if (pending) {
            if (t == pending_start && same_vector(base, pending_base)) {
                pending = false;
                position_valid = true;
                position_time = pending_start;
                position_state = pending_base;
            } else if (t == pending_time && same_vector(base, pending_end)) {
                commit_pending();
            } else {
                history.clear();
                pending = false;
                position_valid = true;
                position_time = t;
                position_state = base;
            }
        } else if (!position_valid || t != position_time || !same_vector(base, position_state)) {
            history.clear();
            position_valid = true;
            position_time = t;
            position_state = base;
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

        int max_order = std::min(5, static_cast<int>(history.size()) + 1);
        int order = 1;
        Coefficients coefficients;
        bool coefficients_valid = false;
        for (int candidate = max_order; candidate >= 1; --candidate) {
            Coefficients candidate_coefficients;
            if (ratios_valid(candidate, t, h) &&
                make_coefficients(candidate, t, h, candidate_coefficients)) {
                order = candidate;
                coefficients = candidate_coefficients;
                coefficients_valid = true;
                break;
            }
        }
        if (!coefficients_valid) {
            set_failure("Invalid implicit input");
            return fail();
        }
        current_error_order = std::max(2, order);

        auto implicit = [&](double time, const Vec& current, const Coefficients& c,
                            int current_order, Vec& out) {
            target = -c.a[1] * current;
            for (int j = 2; j <= current_order; ++j)
                target -= c.a[j] * history[static_cast<std::size_t>(j - 2)].state;
            if (!target.allFinite()) return set_failure("Non-finite residual");
            out = current;

            if (!eval_rhs(time, out, f)) return false;
            if (!derivative(time, out, f)) return false;

            matrix = -c.h_eff * jac;
            matrix.diagonal().array() += 1.0;
            lu.compute(matrix);
            if (!lu.isInvertible()) return set_failure("Singular linear factorization");

            for (int i = 0; i < 20; ++i) {
                if (!eval_rhs(time, out, rhs_value)) return false;
                residual = out - target - c.h_eff * rhs_value;
                if (!residual.allFinite())
                    return set_failure("Non-finite residual", false, i + 1);
                correction = lu.solve(residual);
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

        if (!implicit(t + h, base, coefficients, order, full)) return fail();

        if (order == 1) {
            Coefficients half_coefficients;
            if (!make_coefficients(1, t, h / 2, half_coefficients) ||
                !implicit(t + h / 2, base, half_coefficients, 1, half) ||
                !implicit(t + h, half, half_coefficients, 1, end))
                return fail();
            delta = 2 * (end - full);
        } else {
            Coefficients lower_coefficients;
            if (!make_coefficients(order - 1, t, h, lower_coefficients) ||
                !implicit(t + h, base, lower_coefficients, order - 1, end))
                return fail();
            delta = full - end;
        }
        if (!full.allFinite() || !delta.allFinite()) {
            set_failure("Non-finite error estimate");
            return fail();
        }

        pending = true;
        pending_start = t;
        pending_time = t + h;
        pending_base = base;
        pending_end = full;
        State out = unpack(full, y);
        return Result{out, {delta, base.cwiseAbs().cwiseMax(full.cwiseAbs()), true, nullptr, false, 0},
                      {t, h, y, out}};
    }

    void accept() { commit_pending(); }
    void reject() { pending = false; }
    int error_order() const { return current_error_order; }

private:
    struct HistoryEntry {
        double time;
        Vec state;
    };
    struct Coefficients {
        double h_eff = 0;
        std::array<double, 6> a{};
    };

    std::deque<HistoryEntry> history;
    bool pending = false;
    bool position_valid = false;
    double pending_start = 0, pending_time = 0;
    double position_time = 0;
    Vec pending_base, pending_end, position_state;
    int current_error_order = 2;
    Vec base, target, f, rhs_value, residual, correction, full, half, end, delta;

    void commit_pending() {
        if (!pending) return;
        history.push_front({pending_start, pending_base});
        if (history.size() > 4) history.pop_back();
        position_valid = true;
        position_time = pending_time;
        position_state = pending_end;
        pending = false;
    }

    bool ratios_valid(int order, double t, double h) const {
        if (order == 1) return true;
        if (history.size() < static_cast<std::size_t>(order - 1)) return false;
        std::array<double, 5> intervals{};
        intervals[0] = h;
        intervals[1] = t - history[0].time;
        for (int j = 2; j < order; ++j)
            intervals[static_cast<std::size_t>(j)] =
                history[static_cast<std::size_t>(j - 2)].time -
                history[static_cast<std::size_t>(j - 1)].time;
        for (int j = 0; j < order; ++j) {
            const double interval = intervals[static_cast<std::size_t>(j)];
            if (!std::isfinite(interval) || interval == 0 ||
                (interval < 0) != (h < 0))
                return false;
        }
        for (int j = 0; j + 1 < order; ++j) {
            const double ratio = std::abs(
                intervals[static_cast<std::size_t>(j)] /
                intervals[static_cast<std::size_t>(j + 1)]);
            if (!std::isfinite(ratio) || ratio < 0.2 || ratio > 2) return false;
        }
        return true;
    }

    bool make_coefficients(int order, double t, double h, Coefficients& c) const {
        if (order < 1 || order > 5 ||
            history.size() < static_cast<std::size_t>(order - 1))
            return false;
        std::array<long double, 6> x{};
        x[1] = -static_cast<long double>(h);
        if (order >= 2)
            x[2] = x[1] + static_cast<long double>(history[0].time) - t;
        for (int j = 3; j <= order; ++j)
            x[static_cast<std::size_t>(j)] =
                x[static_cast<std::size_t>(j - 1)] +
                static_cast<long double>(history[static_cast<std::size_t>(j - 2)].time) -
                history[static_cast<std::size_t>(j - 3)].time;

        std::array<long double, 6> derivative{};
        for (int j = 0; j <= order; ++j) {
            if (j == 0) {
                for (int l = 1; l <= order; ++l)
                    derivative[0] += 1 / (x[0] - x[static_cast<std::size_t>(l)]);
            } else {
                long double numerator = 1, denominator = 1;
                for (int l = 0; l <= order; ++l) {
                    if (l == j) continue;
                    denominator *= x[static_cast<std::size_t>(j)] -
                                   x[static_cast<std::size_t>(l)];
                    if (l != 0)
                        numerator *= x[0] - x[static_cast<std::size_t>(l)];
                }
                if (denominator == 0) return false;
                derivative[static_cast<std::size_t>(j)] = numerator / denominator;
            }
            if (!std::isfinite(derivative[static_cast<std::size_t>(j)])) return false;
        }
        if (derivative[0] == 0) return false;

        c.h_eff = static_cast<double>(1 / derivative[0]);
        c.a.fill(0);
        for (int j = 1; j <= order; ++j)
            c.a[static_cast<std::size_t>(j)] =
                static_cast<double>(derivative[static_cast<std::size_t>(j)] / derivative[0]);
        if (!std::isfinite(c.h_eff) || c.h_eff == 0) return false;
        for (int j = 1; j <= order; ++j)
            if (!std::isfinite(c.a[static_cast<std::size_t>(j)])) return false;
        return true;
    }
};

}

#endif
