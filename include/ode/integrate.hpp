#pragma once

#include <algorithm>
#include <cmath>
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

    double t = prob.t0;
    int    n_steps    = 0;
    int    n_rejected = 0;

    State y = prob.y0;
    sampler.init(t, y);

    while (t < t_end) {
        if (max_steps >= 0 && n_steps >= max_steps - n_rejected) {
            auto sol       = sampler.result();
            sol.success    = false;
            sol.message    = "Max step attempts reached";
            sol.n_steps    = n_steps;
            sol.n_rejected = n_rejected;
            return sol;
        }

        double dt = std::min(controller.dt(), t_end - t);
        if (!std::isfinite(dt) || dt <= 0.0 || t + dt <= t) {
            auto sol = sampler.result();
            sol.success = false;
            sol.message = "Step underflow or invalid step";
            sol.n_steps = n_steps;
            sol.n_rejected = n_rejected;
            return sol;
        }

        auto res = stepper.step(prob, t, y, dt);

        if constexpr (requires { res.error; }) {
            double norm_error = res.error(controller.atol(), controller.rtol());
            if (!controller.accept_normalized(norm_error)) {
                ++n_rejected;
                if (!(std::min(controller.dt(), t_end - t) < dt)) {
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

        t += dt;
        y  = res.y;
        ++n_steps;

        if constexpr (requires { res.dense; }) {
            sampler.observe(t, y, res.dense);
        } else {
            sampler.observe(t, y);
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