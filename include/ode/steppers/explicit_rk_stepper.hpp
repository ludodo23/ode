#pragma once

#include <array>
#include <cstddef>
#include <utility>
#include "ode/problem.hpp"
#include "ode/step_result.hpp"
#include "ode/tableaux/explicit.hpp"

namespace ode {

// ════════════════════════════════════════════════════════════════════════════
// Méthodes FIXES
// ════════════════════════════════════════════════════════════════════════════

// ════════════════════════════════════════════════════════════════════════════
// Steppers génériques Runge-Kutta explicites
// - Évite la duplication
// - Sépare la "méthode" (tableau de Butcher) de l’algorithme
// ════════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// Base générique : Runge-Kutta explicite via tableau de Butcher
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Generic explicit Runge-Kutta stepper.
 * @tparam Problem Problem type.
 * @tparam Stages Number of RK stages.
 * @tparam Tableau Butcher tableau provider.
 */
// TODO mettre le Stages dans le tableau
template<typename Problem, typename Tableau>
struct ExplicitRKStepper {
    using State = typename Problem::state_type;
    static constexpr std::size_t Stages = Tableau::stages;

    StepResult<State> step(const Problem& prob,
                           double t,
                           const State& y,
                           double dt) const
    {
        std::array<State, Stages> k;

        // Calcul des étapes intermédiaires
        for (std::size_t i = 0; i < Stages; ++i) {
            State yi = y;

            for (std::size_t j = 0; j < i; ++j) {
                yi = yi + (dt * Tableau::a[i][j]) * k[j];
            }

            k[i] = prob.f(t + Tableau::c[i] * dt, yi);
        }

        // Combinaison finale
        State result = y;
        for (std::size_t i = 0; i < Stages; ++i) {
            result = result + (dt * Tableau::b[i]) * k[i];
        }

        return { result };
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Aliases lisibles
// ─────────────────────────────────────────────────────────────────────────────

template<typename Problem>
using EulerStepper = ExplicitRKStepper<Problem, EulerTableau>;

template<typename Problem>
using RK2Stepper = ExplicitRKStepper<Problem, RK2Tableau>;

template<typename Problem>
using RK4Stepper = ExplicitRKStepper<Problem, RK4Tableau>;

} // namespace ode
