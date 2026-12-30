#pragma once

#include "ode/concept_api.hpp"
#include <algorithm>
#include <cmath>

namespace ode {

// ─── Contrôleur à pas fixe ───────────────────────────────────────────────────

/**
 * @brief Fixed step controller.
 * 
 * Basic controller that always accepts the step and does not change the time step size.
 */
class FixedController {
public:
    /**
     * @brief FixedController constructor.
     * @param dt The fixed time step size to use for all steps.
     */
    explicit FixedController(double dt) : dt_(dt) {}

    /**
     * @brief Get the fixed time step size.
     * @return The fixed time step size.
     */
    double dt() const { return dt_; }

    /**
     * @brief Accept the current step.
     * @return Always returns true.
     */
    template<typename... Args>
    bool accept(Args&&...) { return true; } // Toujours accepté, pas ne change pas

private:
    /**
     * @brief The fixed time step size.
     */
    double dt_;
};

// ─── Contrôleur adaptatif (I-controller par défaut, PI optionnel) ───────────
// Basé sur la norme mixte relative/absolue par composante
// Facteur de sécurité : 0.9, exposant : 1/(q+1) avec q = ordre de l'erreur

/**
 * @brief Adaptive controller.
 * 
 * Adaptive controller that adjusts the time step size based on the estimated error.
 * For normalized error @f$ e_n @f$ and error order @f$ q @f$, the controller uses
 * @f[
 * h_{\mathrm{next}}=h_n\,\operatorname{clip}\left(
 * 0.9\,e_n^{-k_p/q}\,(e_{n-1})^{k_i/q},[0.2,10]\right),
 * @f]
 * followed by clamping to @f$ [h_{\min},h_{\max}] @f$. The integral factor is used
 * only when a previous accepted error is available.
 */
class AdaptiveController {
public:
    /**
     * @brief AdaptiveController constructor.
     * @param dt_init The initial time step size.
     * @param rtol The relative tolerance.
     * @param atol The absolute tolerance.
     * @param dt_min The minimum time step size.
     * @param dt_max The maximum time step size.
     * @param error_order The order of the error estimate.
     * @param kp The proportional gain of the adaptive controller.
     * @param ki The integral gain of the adaptive controller.
     */
    AdaptiveController(double dt_init, double rtol, double atol,
                       double dt_min = 1e-12, double dt_max = 1.0,
                       int error_order = 3, double kp = 1.0, double ki = 0.0)
        : dt_(dt_init), rtol_(rtol), atol_(atol)
        , dt_min_(dt_min), dt_max_(dt_max)
        , exponent_(1.0 / error_order), error_order_(error_order)
        , kp_(kp), ki_(ki)
    {}

    // // Norme scalaire : erreur normalisée sur un état scalaire
    // bool accept(double err, double y)
    // {
    //     double sc = atol_ + rtol_ * std::abs(y);
    //     double e  = std::abs(err) / sc;
    //     return update(e);
    // }

    // Norme vectorielle : on passe la norme globale pre-calculée
    // L'appelant doit calculer norm(error / (atol + rtol * |y|))
    bool accept_normalized(double e_norm)
    {
        return update(e_norm);
    }

    double dt() const { return dt_; }
    void set_attempted_dt(double dt) { dt_ = dt; }
    void set_error_order(int order) {
        if (order > 0 && order != error_order_) {
            error_order_ = order;
            exponent_ = 1.0 / static_cast<double>(order);
            has_previous_error_ = false;
        }
    }
    void set_pi_gains(double kp, double ki) {
        kp_ = kp;
        ki_ = ki;
        has_previous_error_ = false;
    }
    double kp() const { return kp_; }
    double ki() const { return ki_; }
    double atol() const { return atol_; }
    double rtol() const { return rtol_; }

private:
    bool update(double e)
    {
        // Facteur de mise à l'échelle : safety * (1/e)^(1/(q+1))
        constexpr double safety   = 0.9;
        constexpr double min_fac  = 0.2;
        constexpr double max_fac  = 10.0;

        const double current_error = std::max(e, 1e-10);
        double factor = safety * std::pow(1.0 / current_error, kp_ * exponent_);
        if (ki_ != 0.0 && has_previous_error_) {
            const double previous_error = std::max(previous_error_, 1e-10);
            factor *= std::pow(previous_error, ki_ * exponent_);
        }
        factor = std::clamp(factor, min_fac, max_fac);

        const double direction = dt_ < 0.0 ? -1.0 : 1.0;
        const double magnitude = std::clamp(std::abs(dt_) * factor, dt_min_, dt_max_);
        dt_ = direction * magnitude;

        if (e <= 1.0) {
            previous_error_ = e;
            has_previous_error_ = true;
            // Pas accepté : on peut agrandir
            return true;
        } else {
            // Pas rejeté : on réduit
            return false;
        }
    }

    double dt_;
    double rtol_, atol_;
    double dt_min_, dt_max_;
    double exponent_;
    int error_order_;
    double kp_, ki_;
    double previous_error_ = 0.0;
    bool has_previous_error_ = false;
};

} // namespace ode
