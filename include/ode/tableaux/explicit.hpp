#pragma once

#include <array>
#include <cstddef>

#include "ode/steppers/butcher.hpp"

namespace ode {

// ─────────────────────────────────────────────────────────────────────────────
// Tableaux de Butcher
// ─────────────────────────────────────────────────────────────────────────────

// Euler explicite (ordre 1)
struct EulerTableau : ButcherTableau<EulerTableau, 1> {
    static constexpr std::size_t stages = 1;
    static constexpr std::array<double, 1> c = {0.0};
    static constexpr std::array<std::array<double, 1>, 1> a = {{
        {{0.0}}
    }};
    static constexpr std::array<double, 1> b = {1.0};
};

// RK2 Midpoint (ordre 2)
struct RK2Tableau : ButcherTableau<RK2Tableau, 2> {
    static constexpr std::size_t stages = 2;
    static constexpr std::array<double, 2> c = {0.0, 0.5};
    static constexpr std::array<std::array<double, 2>, 2> a = {{
        {{0.0, 0.0}},
        {{0.5, 0.0}}
    }};
    static constexpr std::array<double, 2> b = {0.0, 1.0};
};

// RK4 classique (ordre 4)
struct RK4Tableau : ButcherTableau<RK4Tableau, 4> {
    static constexpr std::size_t stages = 4;
    static constexpr std::array<double, 4> c = {0.0, 0.5, 0.5, 1.0};
    static constexpr std::array<std::array<double, 4>, 4> a = {{
        {{0.0, 0.0, 0.0, 0.0}},
        {{0.5, 0.0, 0.0, 0.0}},
        {{0.0, 0.5, 0.0, 0.0}},
        {{0.0, 0.0, 1.0, 0.0}}
    }};
    static constexpr std::array<double, 4> b = {
        1.0 / 6.0,
        1.0 / 3.0,
        1.0 / 3.0,
        1.0 / 6.0
    };
};

} // namespace ode
