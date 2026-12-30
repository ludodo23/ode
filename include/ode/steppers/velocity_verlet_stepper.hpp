#pragma once


#include "ode/states.hpp"
#include "ode/step_result.hpp"

namespace ode {

// ─── Velocity Verlet (Störmer-Verlet, ordre 2 symplectique) ─────────────────
// Pour SeparableProblem : x'' = a(x)
// 2 évaluations d'accélération par pas.

/**
 * @brief Velocity Verlet (Störmer–Verlet) symplectic integrator.
 *
 * For a separable second-order system @f$ x^{\prime\prime}=a(x) @f$, one step of size @f$ h @f$
 * uses the synchronized kick–drift–kick update
 * @f[
 * v_{1/2}=v_n+\frac{h}{2}a(x_n),\qquad
 * x_{n+1}=x_n+h v_{1/2},\qquad
 * v_{n+1}=v_{1/2}+\frac{h}{2}a(x_{n+1}).
 * @f]
 * The acceleration is evaluated at @f$ x_n @f$ and @f$ x_{n+1} @f$. The method is
 * symplectic for stable step sizes, but it does not provide an adaptive error estimator.
 */
template<typename Problem>
struct VelocityVerletStepper {
    using State = typename Problem::state_type;

    StepResult<State>
    step(const Problem& prob,
         double t,
         const State& z,
         double dt) const
    {
        auto dz0 = prob.f(t, z);

        auto v_mid = z.yp + (dt * 0.5) * dz0.yp;
        auto x_new = z.y  + dt * v_mid;

        State z_tmp{x_new, v_mid};

        auto dz1 = prob.f(t + dt, z_tmp);

        auto v_new = v_mid + (dt * 0.5) * dz1.yp;

        return StepResult<State>{
            State{x_new, v_new}
        };
    }
};

} // namespace ode