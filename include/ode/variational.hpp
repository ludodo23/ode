#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>

#include "ode/problem.hpp"
#include "ode/states.hpp"

namespace ode {

template<class F, class S>
struct VariationalFunction {
    using state_type = AugmentedState<S>;

    F f;
    double parameter;

    VariationalFunction(F function, double p)
        : f(std::move(function)), parameter(p) {}

    state_type operator()(double t, const state_type& z) const {
        const S& y = z.y;
        const S& sensitivity = z.yp;
        S base = f(t, y, parameter);
        S state_term = state_directional_derivative(t, y, sensitivity);
        S parameter_term = parameter_derivative(t, y);
        return {base, state_term + parameter_term};
    }

private:
    static double state_scale(const S& y) {
        double scale = 1.0;
        for (std::size_t i = 0; i < state_size(y); ++i)
            scale = std::max(scale, std::abs(state_at(y, i)));
        return scale;
    }

    double state_step(const S& y) const {
        return std::cbrt(std::numeric_limits<double>::epsilon()) * state_scale(y);
    }

    double parameter_step() const {
        return std::cbrt(std::numeric_limits<double>::epsilon()) *
               std::max(1.0, std::abs(parameter));
    }

    S state_directional_derivative(double t, const S& y, const S& sensitivity) const {
        const double eps = state_step(y);
        const S plus_state = y + (eps * sensitivity);
        const S minus_state = y + ((-eps) * sensitivity);
        const S plus_value = f(t, plus_state, parameter);
        const S minus_value = f(t, minus_state, parameter);
        return (1.0 / (2.0 * eps)) * plus_value +
               ((-1.0 / (2.0 * eps)) * minus_value);
    }

    S parameter_derivative(double t, const S& y) const {
        const double eps = parameter_step();
        const S plus_value = f(t, y, parameter + eps);
        const S minus_value = f(t, y, parameter - eps);
        return (1.0 / (2.0 * eps)) * plus_value +
               ((-1.0 / (2.0 * eps)) * minus_value);
    }
};

template<class F, class S>
auto make_variational_problem(F f, double t0, S y0, double parameter, S sensitivity0) {
    using state_type = AugmentedState<S>;
    using function_type = VariationalFunction<F, S>;
    return ODEProblem<state_type, function_type>(
        function_type(std::move(f), parameter), t0,
        state_type{std::move(y0), std::move(sensitivity0)});
}

}
