#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

#include "ode/controllers.hpp"
#include "ode/problem.hpp"
#include "ode/solution.hpp"
#include "ode/states.hpp"

namespace ode {

template<typename Problem>
struct AugmentedSessionProblem {
    using inner_state_type = typename Problem::state_type;
    using state_type = AugmentedState<inner_state_type>;

    struct Function {
        Problem problem;

        state_type operator()(double t, const state_type& state) const {
            if constexpr (is_separable_v<Problem>) {
                return {state.yp, problem.accel(state.y)};
            } else {
                return {state.yp, problem.f(t, state.y, state.yp)};
            }
        }
    } f;

    double t0;
    state_type y0;

    explicit AugmentedSessionProblem(const Problem& problem)
        : f{problem}, t0(problem.t0), y0(initial_state(problem)) {}

    static state_type initial_state(const Problem& problem) {
        if constexpr (is_separable_v<Problem>) {
            return {problem.y0, problem.v0};
        } else {
            return {problem.y0, problem.yp0};
        }
    }

    void set_initial(double t, const state_type& state) {
        t0 = t;
        y0 = state;
        if constexpr (is_separable_v<Problem>) {
            f.problem.t0 = t;
            f.problem.y0 = state.y;
            f.problem.v0 = state.yp;
        } else {
            f.problem.t0 = t;
            f.problem.y0 = state.y;
            f.problem.yp0 = state.yp;
        }
    }
};

template<typename Problem>
inline constexpr bool session_augmented_v =
    is_second_order_v<Problem> || is_separable_v<Problem>;

template<typename Problem, bool = session_augmented_v<Problem>>
struct SessionStoredProblem {
    using type = Problem;
};

template<typename Problem>
struct SessionStoredProblem<Problem, true> {
    using type = AugmentedSessionProblem<Problem>;
};

template<typename Problem>
using session_stored_problem_t = typename SessionStoredProblem<Problem>::type;

template<typename Problem, typename Method>
class IntegratorSession {
public:
    using stored_problem_type = session_stored_problem_t<Problem>;
    using stepper_type = decltype(Method::template make_stepper<stored_problem_type>(
        std::declval<const stored_problem_type&>()));
    using controller_type = decltype(Method::make_controller(
        std::declval<const Options&>()));
    using state_type = typename stepper_type::State;

    struct Checkpoint {
        stored_problem_type problem;
        stepper_type stepper;
        controller_type controller;
        Options options;
        state_type state;
        double time;
        double direction;
        int steps;
        int rejected;
        bool success;
        std::string message;
    };

    IntegratorSession(Problem problem, Method, Options options)
        : options_(std::move(options))
        , problem_(make_problem_storage(problem))
        , stepper_(Method::template make_stepper<stored_problem_type>(problem_))
        , controller_(Method::make_controller(options_))
        , time_(problem_.t0)
        , state_(problem_.y0)
        , direction_(options_.dt < 0.0 ? -1.0 : 1.0)
        , options_error_(validate_options(options_)) {
        if (options_error_ != nullptr) {
            success_ = false;
            message_ = options_error_;
        } else if (!std::isfinite(time_) || !finite_state(state_)) {
            success_ = false;
            message_ = "Non-finite initial state";
        }
    }

    bool advance_to(double target) {
        n_steps_ = 0;
        n_rejected_ = 0;

        if (options_error_ != nullptr) return fail(options_error_);
        if (!std::isfinite(target)) return fail("Invalid target epoch");
        if (!finite_state(state_)) return fail("Non-finite accepted state");
        if (target == time_) {
            success_ = true;
            message_ = "OK";
            return true;
        }

        const double target_direction = target > time_ ? 1.0 : -1.0;
        if (target_direction != direction_)
            return fail("Target epoch requires a different integration direction");

        constexpr bool fixed_step = std::is_same_v<controller_type, FixedController>;
        const double origin = time_;

        while (direction_ * (target - time_) > 0.0) {
            if (options_.max_steps >= 0 &&
                n_steps_ >= options_.max_steps - n_rejected_)
                return fail("Max step attempts reached");

            const double controller_dt = controller_.dt();
            const double remaining = direction_ * (target - time_);
            double dt = direction_ * std::min(direction_ * controller_dt, remaining);
            double next = time_ + dt;

            if constexpr (fixed_step) {
                const double grid = std::fma(n_steps_ + 1.0, controller_dt, origin);
                next = direction_ > 0.0 ? std::min(grid, target) : std::max(grid, target);
            } else if (direction_ * (target - time_) <= direction_ * dt) {
                next = target;
            }
            dt = next - time_;

            if (!std::isfinite(controller_dt) || direction_ * controller_dt <= 0.0 ||
                !std::isfinite(dt) || direction_ * dt <= 0.0 ||
                direction_ * (next - time_) <= 0.0 ||
                direction_ * (target - next) < 0.0)
                return fail("Step underflow or invalid step");

            auto result = [&]() {
                if constexpr (requires { stepper_.step_deferred(problem_, time_, state_, dt); }) {
                    return stepper_.step_deferred(problem_, time_, state_, dt);
                } else {
                    return stepper_.step(problem_, time_, state_, dt);
                }
            }();
            auto reject_step = [&]() {
                if constexpr (requires { stepper_.reject(); })
                    stepper_.reject();
            };

            if constexpr (fixed_step) {
                if (!finite_state(result.y)) return fail("Non-finite state");
            }

            if constexpr (requires { result.error; }) {
                if constexpr (requires { controller_.set_attempted_dt(dt); })
                    controller_.set_attempted_dt(dt);
                if constexpr (requires { stepper_.error_order(); controller_.set_error_order(1); })
                    controller_.set_error_order(stepper_.error_order());

                const char* failure = nullptr;
                bool retryable = false;
                if constexpr (requires { result.error.failure; result.error.retryable; }) {
                    failure = result.error.failure;
                    retryable = result.error.retryable;
                }
                if (failure != nullptr && !retryable) {
                    reject_step();
                    ++n_rejected_;
                    return fail(failure);
                }

                double error = result.error(controller_.atol(), controller_.rtol());
                if (!finite_state(result.y) || !std::isfinite(error))
                    error = std::numeric_limits<double>::infinity();
                if (!controller_.accept_normalized(error)) {
                    reject_step();
                    ++n_rejected_;
                    const double next_dt = controller_.dt();
                    const double next_remaining = direction_ * (target - time_);
                    if (!std::isfinite(next_dt) || direction_ * next_dt <= 0.0 ||
                        !(std::min(direction_ * next_dt, next_remaining) <
                          direction_ * dt))
                        return fail(failure != nullptr ? failure : "Rejected step cannot be reduced");
                    continue;
                }
                if constexpr (requires { stepper_.accept(); })
                    stepper_.accept();
            }

            time_ = next;
            state_ = result.y;
            ++n_steps_;
        }

        success_ = true;
        message_ = "OK";
        return true;
    }

    Checkpoint checkpoint() const {
        return {problem_, stepper_, controller_, options_, state_, time_, direction_,
                n_steps_, n_rejected_, success_, message_};
    }

    void restore(const Checkpoint& saved) {
        problem_ = saved.problem;
        stepper_ = saved.stepper;
        controller_ = saved.controller;
        options_ = saved.options;
        state_ = saved.state;
        time_ = saved.time;
        direction_ = saved.direction;
        n_steps_ = saved.steps;
        n_rejected_ = saved.rejected;
        success_ = saved.success;
        message_ = saved.message;
    }

    bool reset(double t, const state_type& state) {
        if (options_error_ != nullptr) return fail(options_error_);
        if (!std::isfinite(t)) return fail("Invalid reset epoch");
        if (!finite_state(state)) return fail("Non-finite reset state");

        set_problem_initial(t, state);
        time_ = t;
        state_ = state;
        reset_history();
        n_steps_ = 0;
        n_rejected_ = 0;
        success_ = true;
        message_ = "OK";
        return true;
    }

    bool reset(const Problem& problem) {
        if (options_error_ != nullptr) return fail(options_error_);
        stored_problem_type replacement = make_problem_storage(problem);
        if (!std::isfinite(replacement.t0) || !finite_state(replacement.y0))
            return fail("Non-finite initial state");

        problem_ = std::move(replacement);
        time_ = problem_.t0;
        state_ = problem_.y0;
        reset_history();
        n_steps_ = 0;
        n_rejected_ = 0;
        success_ = true;
        message_ = "OK";
        return true;
    }

    double time() const { return time_; }
    const state_type& state() const { return state_; }
    double next_step() const { return controller_.dt(); }
    bool success() const { return success_; }
    const std::string& message() const { return message_; }
    int n_steps() const { return n_steps_; }
    int n_rejected() const { return n_rejected_; }

private:
    static stored_problem_type make_problem_storage(const Problem& problem) {
        if constexpr (session_augmented_v<Problem>) {
            return stored_problem_type(problem);
        } else {
            return problem;
        }
    }

    static const char* validate_options(const Options& options) {
        if (!std::isfinite(options.rtol) || !std::isfinite(options.atol) ||
            options.rtol < 0.0 || options.atol < 0.0)
            return "Invalid tolerances";
        if (!std::isfinite(options.pi_kp) || !std::isfinite(options.pi_ki) ||
            options.pi_kp < 0.0 || options.pi_ki < 0.0)
            return "Invalid PI controller gains";
        if (!std::isfinite(options.dt) || options.dt == 0.0)
            return "Invalid time step";
        if (!std::isfinite(options.dt_min) || options.dt_min < 0.0 ||
            !std::isfinite(options.dt_max) || options.dt_max <= 0.0 ||
            options.dt_max < options.dt_min)
            return "Invalid step bounds";
        return nullptr;
    }

    static bool finite_state(const state_type& value) {
        for (std::size_t i = 0; i < state_size(value); ++i) {
            if (!std::isfinite(state_at(value, i))) return false;
        }
        return true;
    }

    bool fail(const char* message) {
        success_ = false;
        message_ = message;
        return false;
    }

    void set_problem_initial(double t, const state_type& state) {
        if constexpr (session_augmented_v<Problem>) {
            problem_.set_initial(t, state);
        } else {
            problem_.t0 = t;
            problem_.y0 = state;
        }
    }

    void reset_history() {
        stepper_ = Method::template make_stepper<stored_problem_type>(problem_);
        options_.dt = direction_ * std::abs(options_.dt);
        controller_ = Method::make_controller(options_);
    }

    Options options_;
    stored_problem_type problem_;
    stepper_type stepper_;
    controller_type controller_;
    double time_;
    state_type state_;
    double direction_;
    const char* options_error_;
    int n_steps_ = 0;
    int n_rejected_ = 0;
    bool success_ = true;
    std::string message_ = "OK";
};

template<typename Problem, typename Method>
auto make_integrator(Problem problem, Method method, Options options = {}) {
    return IntegratorSession<Problem, Method>(
        std::move(problem), method, std::move(options));
}

}
