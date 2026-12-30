#pragma once

#include <cmath>

#include "ode/states.hpp"
#include "ode/step_result.hpp"

namespace ode {

template<typename Problem>
struct YoshidaStepper {
    using State = typename Problem::state_type;

    StepResult<State>
    step(const Problem& prob,
         double t,
         const State& z,
         double dt) const
    {
        const double cbrt2 = std::cbrt(2.0);
        const double w1 = 1.0 / (2.0 - cbrt2);
        const double w0 = -cbrt2 / (2.0 - cbrt2);
        const double h1 = w1 * dt;
        const double h0 = w0 * dt;

        auto dz0 = prob.f(t, z);
        auto v1 = z.yp + (0.5 * h1) * dz0.yp;
        auto x1 = z.y + h1 * v1;

        State z1{x1, v1};
        auto dz1 = prob.f(t + h1, z1);
        auto v2 = v1 + (0.5 * (h1 + h0)) * dz1.yp;
        auto x2 = x1 + h0 * v2;

        State z2{x2, v2};
        auto dz2 = prob.f(t + h1 + h0, z2);
        auto v3 = v2 + (0.5 * (h0 + h1)) * dz2.yp;
        auto x3 = x2 + h1 * v3;

        State z3{x3, v3};
        auto dz3 = prob.f(t + dt, z3);
        auto v4 = v3 + (0.5 * h1) * dz3.yp;

        return StepResult<State>{State{x3, v4}};
    }
};

} // namespace ode
