#pragma once

#include <array>
#include <cstddef>
#include <utility>
#include "ode/problem.hpp"
#include "ode/step_result.hpp"
#include "ode/steppers/workspace.hpp"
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
    using Workspace = stepper::RKWorkspace<State, Stages>;

    StepResult<State> step(const Problem& prob,
                           double t,
                           const State& y,
                           double dt) const
    {
        stepper::compute_stages<Problem, Tableau>(prob, t, y, dt, workspace_);

        auto& result = workspace_.result();
        result = y;
        const auto& b = stepper::tableau_b<Tableau>();
        for (std::size_t i = 0; i < Stages; ++i) {
            stepper::add_scaled(result, dt * b[i], workspace_.stages()[i]);
        }

        return {result};
    }

private:
    mutable Workspace workspace_{};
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
