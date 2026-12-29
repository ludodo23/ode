#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <type_traits>
#include <utility>

#include "ode/concept_api.hpp"

namespace ode {

template<StateType S>
struct Event {
    template<typename G>
        requires EventFunction<std::decay_t<G>, S>
    Event(G&& func, int dir = 0, bool term = false)
        : g(std::forward<G>(func)), direction(dir), terminal(term)
    {}

    std::function<double(double, const S&)> g;
    int direction = 0;
    bool terminal = false;
};

namespace detail {

template<typename State>
struct EventRoot {
    bool found;
    bool valid;
    double t;
    State y;
};

inline bool event_direction_matches(int direction, double before, double after)
{
    if (direction == 0) return true;
    if (direction > 0) return before <= 0.0 && after >= 0.0;
    return before >= 0.0 && after <= 0.0;
}

template<typename State, typename G, typename StateAt>
EventRoot<State> find_event_root(double t0, double g0, double t1, double g1,
                                 G& g, StateAt&& state_at)
{
    if (!std::isfinite(g0) || !std::isfinite(g1))
        return {false, false, t1, state_at(t1)};
    if (g0 == 0.0) return {true, true, t0, state_at(t0)};
    if (g1 == 0.0) return {true, true, t1, state_at(t1)};
    if ((g0 < 0.0 && g1 < 0.0) || (g0 > 0.0 && g1 > 0.0))
        return {false, true, t1, state_at(t1)};

    double left = t0;
    double right = t1;
    double left_value = g0;
    const double tolerance = 1e-12 * std::max({1.0, std::abs(t0), std::abs(t1)});

    for (int i = 0; i < 80; ++i) {
        const double mid = left + (right - left) * 0.5;
        if (mid == left || mid == right) break;

        const double value = g(mid, state_at(mid));
        if (!std::isfinite(value)) return {false, false, mid, state_at(mid)};
        if (value == 0.0) return {true, true, mid, state_at(mid)};

        if ((left_value < 0.0 && value > 0.0) ||
            (left_value > 0.0 && value < 0.0)) {
            right = mid;
        } else {
            left = mid;
            left_value = value;
        }
        if (std::abs(right - left) <= tolerance) break;
    }

    const double t = left + (right - left) * 0.5;
    return {true, true, t, state_at(t)};
}

} // namespace detail

} // namespace ode
