#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <utility>
#include "ode/problem.hpp"
#include "ode/step_result.hpp"
#include "ode/steppers/workspace.hpp"
#include "ode/tableaux/embedded.hpp"
#include "ode/tableaux/dop853.hpp"

namespace ode {

// ════════════════════════════════════════════════════════════════════════════
// Méthodes ADAPTATIVES (embedded RK)
// ════════════════════════════════════════════════════════════════════════════

// ════════════════════════════════════════════════════════════════════════════
// Steppers adaptatifs génériques (Embedded Runge-Kutta)
// - Sépare tableau de Butcher + solution haute/basse précision
// - Mutualise RK23 / RK45 / futurs DOP853, Cash-Karp, Fehlberg...
// - Dense output spécialisé par méthode
// ════════════════════════════════════════════════════════════════════════════

// ─────────────────────────────────────────────────────────────────────────────
// Base générique Embedded RK
// ─────────────────────────────────────────────────────────────────────────────
/**
 * @brief Generic embedded Runge-Kutta stepper for adaptive time-stepping.
 * @tparam Problem Problem type.
 * @tparam Stages Number of RK stages.
 * @tparam Tableau Butcher tableau provider (with b_high, b_low, fsal, etc.).
 * 
 * The step() method computes both the high-order and low-order solutions, estimates the error, and constructs
 * the dense output polynomial.
 * 
 */
// TODO: mettre le Stages dans le tableau.
template<typename Problem,
         typename Tableau>
struct EmbeddedRKStepper {
    using State = typename Problem::state_type;
    static constexpr std::size_t Stages = Tableau::stages;
    using Dense = typename Tableau::dense_type;
    using Error = typename Tableau::error_type;
    using Result = AdaptiveStepResult<State, Dense, Error>;
    using Workspace = stepper::RKWorkspace<State, Stages>;

    /**
     * @brief Compute a single adaptive step.
     * 
     * For a step of size @f$ h @f$ and @f$ s @f$ stages, the intermediate stages are
     * @f[
     * k_i=f\left(t+c_i h,\;y+h\sum_{j=1}^{i-1}a_{ij}k_j\right),
     * \qquad i=1,\ldots,s.
     * @f]
     * The high-order solution is
     * @f[
     * y_{\mathrm{high}}=y+h\sum_{i=1}^{s}b_i^{\mathrm{high}}k_i.
     * @f]
     * If FSAL is available, the additional stage is
     * @f[
     * k_{\mathrm{FSAL}}=f(t+h,y_{\mathrm{high}}).
     * @f]
     * If `fsal_embedded` is enabled, the lower-order solution is
     * @f[
     * y_{\mathrm{low}}=y+h\left(\sum_{i=1}^{s}b_i^{\mathrm{low}}k_i
     * +b_{\mathrm{FSAL}}^{\mathrm{low}}k_{\mathrm{FSAL}}\right).
     * @f]
     * Otherwise, the FSAL term is omitted. The embedded error is based on
     * @f$ y_{\mathrm{high}}-y_{\mathrm{low}} @f$, and the dense output polynomial is
     * constructed with the provided `DenseOutput` type.
     * 
     * The returned AdaptiveStepResult contains:
     * - y: the high-order solution at the end of the step.
     * - error: the estimated error.
     * - dense: the dense output polynomial for interpolation within the step.
     * 
     * @param prob Problem instance.
     * @param t Current time.
     * @param y Current state.
     * @param dt Time step.
     * @return Adaptive step result.
     */
    Result step(const Problem& prob,
                double t,
                const State& y,
                double dt) const
    {
        auto computed = compute(prob, t, y, dt);
        return {computed.y, computed.error, make_dense(prob, t, y, computed.y, dt)};
    }

    Result step_deferred(const Problem& prob,
                         double t,
                         const State& y,
                         double dt) const
        requires std::default_initializable<Dense> && std::assignable_from<Dense&, Dense>
    {
        auto computed = compute(prob, t, y, dt);
        return {computed.y, computed.error, Dense{}};
    }

    Dense make_dense(const Problem& prob,
                     double t,
                     const State& y,
                     const State& y_next,
                     double dt) const
    {
        return Tableau::make_dense(prob, t, y, y_next, dt,
                                   workspace_.stages(), workspace_.fsal());
    }

    void accept()
    {
        if constexpr (Tableau::fsal) {
            workspace_.reused_fsal() = workspace_.fsal();
            workspace_.fsal_ready() = workspace_.candidate_valid();
        } else {
            workspace_.fsal_ready() = false;
        }
        workspace_.candidate_valid() = false;
    }

    void reject()
    {
        workspace_.fsal_ready() = false;
        workspace_.candidate_valid() = false;
    }

private:
    struct ComputedStep {
        State y;
        Error error;
    };

    ComputedStep compute(const Problem& prob,
                         double t,
                         const State& y,
                         double dt) const
    {
        workspace_.candidate_valid() = false;
        std::size_t first_stage = 0;

        if constexpr (Tableau::fsal) {
            if (workspace_.fsal_ready()) {
                workspace_.stages()[0] = workspace_.reused_fsal();
                workspace_.fsal_ready() = false;
                first_stage = 1;
            }
        }

        stepper::compute_stages<Problem, Tableau>(prob, t, y, dt, workspace_, first_stage);

        auto& y_high = workspace_.high_order();
        y_high = y;
        const auto& b_high = stepper::tableau_b_high<Tableau>();
        for (std::size_t i = 0; i < Stages; ++i) {
            stepper::add_scaled(y_high, dt * b_high[i], workspace_.stages()[i]);
        }

        if constexpr (Tableau::fsal) {
            workspace_.fsal() = prob.f(t + dt, y_high);
            workspace_.candidate_valid() = true;
        }

        auto error = Tableau::compute_error(y, y_high, workspace_.stages(),
                                            workspace_.fsal(), dt);
        return {y_high, error};
    }

    mutable Workspace workspace_{};
};

/** @brief RK23 stepper for adaptive time-stepping.
 * 
 * This struct implements the RK23 method, which is a 3-stage embedded Runge-Kutta method of orders 3 and 2. It uses the RK23Tableau for the coefficients and the RK23DenseOutput for interpolation. The step() method computes both the high-order and low-order solutions, estimates the error, and constructs the dense output polynomial for interpolation within the step.
 */
template<typename Problem>
using RK23Stepper = EmbeddedRKStepper<Problem, RK23Tableau<typename Problem::state_type>>;


/**
 * @brief RK45 Dormand–Prince stepper for adaptive time-stepping.
 * 
 * This struct implements the RK45 method, which is a 6-stage embedded Runge-Kutta method of orders 5 and 4. It uses the RK45Tableau for the coefficients and the RK45DenseOutput for interpolation. The step() method computes both the high-order and low-order solutions, estimates the error, and constructs the dense output polynomial for interpolation within the step.
 */
template<typename Problem>
using RK45Stepper = EmbeddedRKStepper<Problem, RK45Tableau<typename Problem::state_type>>;

template<typename Problem>
using Dop853Stepper = EmbeddedRKStepper<Problem, DOP853Tableau<typename Problem::state_type>>;

} // namespace ode
