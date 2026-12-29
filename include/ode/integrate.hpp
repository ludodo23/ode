#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include "ode/problem.hpp"
#include "ode/controllers.hpp"
#include "ode/samplers.hpp"

namespace ode {

/**
 * @brief Integrate an ODE problem using a given stepper and controller.
 *
 * Handles both standard first-order problems and separable problems (e.g. Verlet).
 * For separable problems, the state is split into (y, yp) = (x, v) and the stepper
 * receives an AugmentedState. The sampler always receives an AugmentedState for
 * separable problems, yielding a Solution<S> with both y and yp filled.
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
 * @return The solution containing the integrated values.
 */
template<typename Problem, typename Stepper,
         typename Controller, typename Sampler>
auto integrate(const Problem& prob,
               Stepper&       stepper,
               Controller&    controller,
               Sampler&       sampler,
               double         t_end,
               int            max_steps = 1'000'000)
{
    using State = typename Stepper::State;
    constexpr bool fixed_step = std::is_same_v<Controller, FixedController>;

    double t = prob.t0;
    const double direction = (t_end >= prob.t0) ? 1.0 : -1.0;
    int    n_steps    = 0;
    int    n_rejected = 0;

    State y = prob.y0;
    sampler.init(t, y);

    auto finite_state = [](const State& value) {
        for (std::size_t i = 0; i < state_size(value); ++i) {
            if (!std::isfinite(state_at(value, i))) return false;
        }
        return true;
    };

    if (!finite_state(y)) {
        auto sol = sampler.result();
        sol.success = false;
        sol.message = "Non-finite initial state";
        sol.n_steps = n_steps;
        sol.n_rejected = n_rejected;
        return sol;
    }

    while (direction * (t_end - t) > 0.0) {
        if (max_steps >= 0 && n_steps >= max_steps - n_rejected) {
            auto sol       = sampler.result();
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
            auto sol = sampler.result();
            sol.success = false;
            sol.message = "Step underflow or invalid step";
            sol.n_steps = n_steps;
            sol.n_rejected = n_rejected;
            return sol;
        }

        auto res = stepper.step(prob, t, y, dt);

        if constexpr (fixed_step) {
            if (!finite_state(res.y)) {
                auto sol = sampler.result();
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
            double norm_error = res.error(controller.atol(), controller.rtol());
            if (!controller.accept_normalized(norm_error)) {
                ++n_rejected;
                const double next_dt = controller.dt();
                const double next_remaining = direction * (t_end - t);
                if (!std::isfinite(next_dt) || direction * next_dt <= 0.0 ||
                    !(std::min(direction * next_dt, next_remaining) < direction * dt)) {
                    auto sol = sampler.result();
                    sol.success = false;
                    sol.message = "Rejected step cannot be reduced";
                    sol.n_steps = n_steps;
                    sol.n_rejected = n_rejected;
                    return sol;
                }
                continue;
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
    }

    if constexpr (requires { sampler.complete(); }) {
        if (!sampler.complete()) {
            auto sol = sampler.result();
            sol.success = false;
            sol.message = "Missing requested sampling epochs";
            sol.n_steps = n_steps;
            sol.n_rejected = n_rejected;
            return sol;
        }
    }

    auto sol       = sampler.result();
    sol.n_steps    = n_steps;
    sol.n_rejected = n_rejected;
    if (t != t_end) {
        sol.success = false;
        sol.message = "Integration did not reach target epoch";
    }
    return sol;
}

} // namespace ode