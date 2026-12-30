#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include "ode/problem.hpp"
#include "ode/events.hpp"
#include "ode/controllers.hpp"
#include "ode/samplers.hpp"

namespace ode {

/**
 * @brief Integrate an ODE problem using a given stepper and controller.
 *
 * Handles both standard first-order problems and separable problems (e.g. Verlet).
 * For separable problems, the state is split into @f$ y=x @f$ and @f$ y^p=v @f$.
 * The stepper receives an AugmentedState. The sampler always receives an AugmentedState for
 * separable problems, yielding a Solution with both position and velocity filled.
 *
 * @tparam Problem    The type of the ODE problem.
 * @tparam Stepper    The type of the stepper.
 * @tparam Controller The type of the controller (unused for fixed-step methods).
 * @tparam Sampler    The type of the sampler.
 * @param prob        The ODE problem to integrate.
 * @param stepper     The stepper to use for integration.
 * @param controller  The controller to use for step size control.
 * @param sampler     The sampler to use for collecting the solution.
 * @param t_end       The end time of the integration.
 * @param max_steps   The maximum number of steps to take.
 * @param events      The optional list of events.
 * @return The solution containing the integrated values.
 */
template<typename Problem, typename Stepper,
         typename Controller, typename Sampler,
         typename EventState = typename Stepper::State>
auto integrate(const Problem& prob,
               Stepper&       stepper,
               Controller&    controller,
               Sampler&       sampler,
               double         t_end,
               int            max_steps = 1'000'000,
               const std::vector<Event<EventState>>* events = nullptr)
{
    using State = typename Stepper::State;
    constexpr bool fixed_step = std::is_same_v<Controller, FixedController>;

    double t = prob.t0;
    const double direction = (t_end >= prob.t0) ? 1.0 : -1.0;
    int    n_steps    = 0;
    int    n_rejected = 0;

    State y = prob.y0;
    sampler.init(t, y);

    std::vector<double> event_values;
    std::vector<double> event_times;
    std::vector<State> event_states;
    std::vector<std::size_t> event_indices;
    std::vector<bool> event_terminal;

    auto make_result = [&]() {
        auto sol = sampler.result();
        sol.t_events = event_times;
        sol.y_events.clear();
        sol.yp_events.clear();
        for (const auto& state : event_states) {
            if constexpr (is_augmented_v<State>) {
                sol.y_events.push_back(state.y);
                sol.yp_events.push_back(state.yp);
            } else {
                sol.y_events.push_back(state);
            }
        }
        sol.event_indices = event_indices;
        sol.terminal_events = event_terminal;
        return sol;
    };

    auto record_event = [&](std::size_t index, double time, const State& state) {
        event_times.push_back(time);
        event_states.push_back(state);
        event_indices.push_back(index);
        event_terminal.push_back((*events)[index].terminal);
    };

    auto finite_state = [](const State& value) {
        for (std::size_t i = 0; i < state_size(value); ++i) {
            if (!std::isfinite(state_at(value, i))) return false;
        }
        return true;
    };

    if (!finite_state(y)) {
        auto sol = make_result();
        sol.success = false;
        sol.message = "Non-finite initial state";
        sol.n_steps = n_steps;
        sol.n_rejected = n_rejected;
        return sol;
    }

    if (events != nullptr && !events->empty()) {
        event_values.reserve(events->size());
        bool terminal_initial = false;
        for (std::size_t i = 0; i < events->size(); ++i) {
            const double value = (*events)[i].g(t, y);
            if (!std::isfinite(value)) {
                auto sol = make_result();
                sol.success = false;
                sol.message = "Non-finite event";
                sol.n_steps = n_steps;
                sol.n_rejected = n_rejected;
                return sol;
            }
            event_values.push_back(value);
            if (value == 0.0) {
                record_event(i, t, y);
                terminal_initial = terminal_initial || (*events)[i].terminal;
            }
        }
        if (terminal_initial) {
            auto sol = make_result();
            sol.success = true;
            sol.message = "Terminal event";
            sol.n_steps = n_steps;
            sol.n_rejected = n_rejected;
            return sol;
        }
    }

    while (direction * (t_end - t) > 0.0) {
        if (max_steps >= 0 && n_steps >= max_steps - n_rejected) {
            auto sol       = make_result();
            sol.success    = false;
            sol.message    = "Max step attempts reached";
            sol.n_steps    = n_steps;
            sol.n_rejected = n_rejected;
            return sol;
        }

        const double controller_dt = controller.dt();
        const double remaining = direction * (t_end - t);
        double dt = direction * std::min(direction * controller_dt, remaining);
        double t_next = t + dt;
        if constexpr (fixed_step) {
            // Anchor the grid at t0 to avoid accumulating time-rounding errors.
            const double grid = std::fma(n_steps + 1.0, controller_dt, prob.t0);
            t_next = direction > 0.0 ? std::min(grid, t_end) : std::max(grid, t_end);
            dt = t_next - t;
        }
        if (!std::isfinite(controller_dt) || direction * controller_dt <= 0.0 ||
            !std::isfinite(dt) || direction * dt <= 0.0 ||
            direction * (t_next - t) <= 0.0) {
            auto sol = make_result();
            sol.success = false;
            sol.message = "Step underflow or invalid step";
            sol.n_steps = n_steps;
            sol.n_rejected = n_rejected;
            return sol;
        }

        auto res = [&]() {
            if constexpr (requires { stepper.step_deferred(prob, t, y, dt); }) {
                return stepper.step_deferred(prob, t, y, dt);
            } else {
                return stepper.step(prob, t, y, dt);
            }
        }();
        auto reject_step = [&]() {
            if constexpr (requires { stepper.reject(); })
                stepper.reject();
        };

        if constexpr (fixed_step) {
            if (!finite_state(res.y)) {
                auto sol = make_result();
                sol.success = false;
                sol.message = "Non-finite state";
                sol.n_steps = n_steps;
                sol.n_rejected = n_rejected;
                return sol;
            }
        }

        if constexpr (requires { res.error; }) {
            if constexpr (requires { controller.set_attempted_dt(dt); })
                controller.set_attempted_dt(dt);
            if constexpr (requires { stepper.error_order(); controller.set_error_order(1); })
                controller.set_error_order(stepper.error_order());

            const char* failure = nullptr;
            bool retryable = false;
            if constexpr (requires { res.error.failure; res.error.retryable; }) {
                failure = res.error.failure;
                retryable = res.error.retryable;
            }
            if (failure != nullptr && !retryable) {
                reject_step();
                ++n_rejected;
                auto sol = make_result();
                sol.success = false;
                sol.message = failure;
                sol.n_steps = n_steps;
                sol.n_rejected = n_rejected;
                return sol;
            }

            double norm_error = res.error(controller.atol(), controller.rtol());
            if (!controller.accept_normalized(norm_error)) {
                reject_step();
                ++n_rejected;
                const double next_dt = controller.dt();
                const double next_remaining = direction * (t_end - t);
                if (!std::isfinite(next_dt) || direction * next_dt <= 0.0 ||
                    !(std::min(direction * next_dt, next_remaining) < direction * dt)) {
                    auto sol = make_result();
                    sol.success = false;
                    sol.message = failure != nullptr ? failure : "Rejected step cannot be reduced";
                    sol.n_steps = n_steps;
                    sol.n_rejected = n_rejected;
                    return sol;
                }
                continue;
            }
            if constexpr (requires { stepper.accept(); })
                stepper.accept();
        }

        if constexpr (requires { res.dense; }) {
            if constexpr (requires { stepper.step_deferred(prob, t, y, dt); } &&
                          requires { stepper.make_dense(prob, t, y, res.y, dt); }) {
                res.dense = stepper.make_dense(prob, t, y, res.y, dt);
            }
        }

        struct Candidate {
            std::size_t index;
            double t;
            State y;
        };
        std::vector<Candidate> candidates;
        std::vector<double> next_values;

        if (events != nullptr && !events->empty()) {
            next_values.reserve(events->size());
            for (const auto& event : *events) {
                const double value = event.g(t_next, res.y);
                if (!std::isfinite(value)) {
                    auto sol = make_result();
                    sol.success = false;
                    sol.message = "Non-finite event";
                    sol.n_steps = n_steps;
                    sol.n_rejected = n_rejected;
                    return sol;
                }
                next_values.push_back(value);
            }

            for (std::size_t i = 0; i < events->size(); ++i) {
                const double before = event_values[i];
                const double after = next_values[i];
                const bool endpoint_root = after == 0.0 && before != 0.0;
                const bool sign_change =
                    (before < 0.0 && after > 0.0) ||
                    (before > 0.0 && after < 0.0);
                if ((!endpoint_root && !sign_change) ||
                    !ode::events::event_direction_matches((*events)[i].direction, before, after))
                    continue;

                auto state_at = [&](double time) {
                    if constexpr (requires { res.dense; }) {
                        return res.dense(time);
                    } else {
                        const double alpha = (time - t) / (t_next - t);
                        return (1.0 - alpha) * y + alpha * res.y;
                    }
                };
                auto root = ode::events::find_event_root<State>(
                    t, before, t_next, after, (*events)[i].g, state_at);
                if (!root.valid) {
                    auto sol = make_result();
                    sol.success = false;
                    sol.message = "Non-finite event";
                    sol.n_steps = n_steps;
                    sol.n_rejected = n_rejected;
                    return sol;
                }
                if (root.found) candidates.push_back({i, root.t, root.y});
            }

            std::vector<const Candidate*> ordered;
            ordered.reserve(candidates.size());
            for (const auto& candidate : candidates) ordered.push_back(&candidate);
            std::sort(ordered.begin(), ordered.end(),
                [&](const Candidate* a, const Candidate* b) {
                    if (a->t != b->t)
                        return direction > 0.0 ? a->t < b->t : a->t > b->t;
                    return a->index < b->index;
                });

            const Candidate* terminal_candidate = nullptr;
            for (const Candidate* candidate : ordered) {
                if (!(*events)[candidate->index].terminal) continue;
                if (terminal_candidate == nullptr ||
                    (direction > 0.0 ? candidate->t < terminal_candidate->t
                                     : candidate->t > terminal_candidate->t)) {
                    terminal_candidate = candidate;
                }
            }

            const double terminal_tolerance = terminal_candidate == nullptr ? 0.0 :
                1e-12 * std::max({1.0, std::abs(terminal_candidate->t),
                                  std::abs(t), std::abs(t_next)});
            for (const Candidate* candidate : ordered) {
                const bool before_terminal = terminal_candidate == nullptr ||
                    (direction > 0.0
                        ? candidate->t <= terminal_candidate->t + terminal_tolerance
                        : candidate->t >= terminal_candidate->t - terminal_tolerance);
                if (before_terminal)
                    record_event(candidate->index, candidate->t, candidate->y);
            }

            if (terminal_candidate != nullptr) {
                t = terminal_candidate->t;
                y = terminal_candidate->y;
                ++n_steps;
                if constexpr (requires { res.dense; }) {
                    sampler.observe(t, y, res.dense);
                } else {
                    sampler.observe(t, y);
                }
                auto sol = make_result();
                sol.success = true;
                sol.message = "Terminal event";
                sol.n_steps = n_steps;
                sol.n_rejected = n_rejected;
                return sol;
            }
        }

        t = t_next;
        y  = res.y;
        ++n_steps;

        if constexpr (requires { res.dense; }) {
            sampler.observe(t, y, res.dense);
        } else {
            sampler.observe(t, y);
        }
        if (events != nullptr && !events->empty())
            event_values = std::move(next_values);
    }

    if constexpr (requires { sampler.complete(); }) {
        if (!sampler.complete()) {
            auto sol = make_result();
            sol.success = false;
            sol.message = "Missing requested sampling epochs";
            sol.n_steps = n_steps;
            sol.n_rejected = n_rejected;
            return sol;
        }
    }

    auto sol       = make_result();
    sol.n_steps    = n_steps;
    sol.n_rejected = n_rejected;
    if (t != t_end) {
        sol.success = false;
        sol.message = "Integration did not reach target epoch";
    }
    return sol;
}

} // namespace ode