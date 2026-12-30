#pragma once

#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "ode/integrate.hpp"
#include "ode/steppers.hpp"
#include "ode/controllers.hpp"
#include "ode/samplers.hpp"

namespace ode {

// ════════════════════════════════════════════════════════════════════════════
// Tags de méthodes
// ════════════════════════════════════════════════════════════════════════════

/**
 * @brief Tag struct for the Euler method.
 * 
 * This struct serves as a tag for the Euler method, which is a first-order explicit Runge-Kutta method. It provides static member functions to create the appropriate stepper, controller, and sampler for the Euler method. The make_stepper function returns an instance of EulerStepper, which implements the Euler integration scheme. The make_controller function returns a FixedController with a time step specified in the options. The make_sampler function returns a BasicSampler that will be used to store the results of the integration at each time step.
 * 
 * We remind the reader that the Euler method is a simple and straightforward integration scheme, but it is not very accurate and can be unstable for stiff problems or long integration times. It is often used for educational purposes or as a baseline for comparison with more advanced methods.
 * The update rule is
 * @f[
 * y_{n+1}=y_n+h\,f(t_n,y_n),
 * @f]
 * where @f$ h @f$ is the time step and @f$ f(t,y) @f$ is the right-hand side.
 */
struct Euler {
    template<typename P> static auto make_stepper(const P&) { return EulerStepper<P>{}; }
    static auto make_controller(const Options& o) { return FixedController{o.dt}; }
    template<typename S> static auto make_sampler(const Options&) { return BasicSampler<S>{}; }
};

/** @brief Tag struct for the RK2 method.
 * 
 * This struct serves as a tag for the RK2 method, which is a second-order explicit Runge-Kutta method. It provides static member functions to create the appropriate stepper, controller, and sampler for the RK2 method. The make_stepper function returns an instance of RK2Stepper, which implements the RK2 integration scheme. The make_controller function returns a FixedController with a time step specified in the options. The make_sampler function returns a BasicSampler that will be used to store the results of the integration at each time step.
 * 
 * We remind the reader that the RK2 method, also known as the midpoint method, is a simple improvement over the Euler method that provides better accuracy by using an intermediate slope. It is still not suitable for stiff problems, but it can be a good choice for non-stiff problems where a moderate level of accuracy is sufficient.
 * The midpoint update is
 * @f[
 * k_1=f(t_n,y_n),\qquad
 * k_2=f\left(t_n+\frac{h}{2},\,y_n+\frac{h}{2}k_1\right),
 * @f]
 * @f[
 * y_{n+1}=y_n+h k_2.
 * @f]
 */
struct RK2 {
    template<typename P> static auto make_stepper(const P&) { return RK2Stepper<P>{}; }
    static auto make_controller(const Options& o) { return FixedController{o.dt}; }
    template<typename S> static auto make_sampler(const Options&) { return BasicSampler<S>{}; }
};

/** @brief Tag struct for the RK4 method.
 * 
 * This struct serves as a tag for the RK4 method, which is a fourth-order explicit Runge-Kutta method. It provides static member functions to create the appropriate stepper, controller, and sampler for the RK4 method. The make_stepper function returns an instance of RK4Stepper, which implements the RK4 integration scheme. The make_controller function returns a FixedController with a time step specified in the options. The make_sampler function returns a BasicSampler that will be used to store the results of the integration at each time step.
 * 
 * We remind the reader that the RK4 method is a widely used integration scheme that provides good accuracy for non-stiff problems. It is more computationally expensive than lower-order methods but offers a good balance between accuracy and computational effort.
 * The classical RK4 stages are
 * @f[
 * k_1=f(t_n,y_n),\qquad
 * k_2=f\left(t_n+\frac{h}{2},\,y_n+\frac{h}{2}k_1\right),
 * @f]
 * @f[
 * k_3=f\left(t_n+\frac{h}{2},\,y_n+\frac{h}{2}k_2\right),\qquad
 * k_4=f(t_n+h,y_n+h k_3),
 * @f]
 * @f[
 * y_{n+1}=y_n+\frac{h}{6}(k_1+2k_2+2k_3+k_4).
 * @f]
 */
struct RK4 {
    template<typename P> static auto make_stepper(const P&) { return RK4Stepper<P>{}; }
    static auto make_controller(const Options& o) { return FixedController{o.dt}; }
    template<typename S> static auto make_sampler(const Options&) { return BasicSampler<S>{}; }
};

// Pour les méthodes adaptatives, on ne peut pas retourner des types différents
// selon t_eval depuis une même fonction (types incompatibles).
// On utilise BasicSampler par défaut ; TEvalSampler nécessite un appel explicite.
// TODO : utiliser std::variant ou une abstraction polymorphe pour unifier.

/** @brief Tag struct for the RK23 method.
 * 
 * This struct serves as a tag for the RK23 method, which is a 3-stage embedded Runge-Kutta method of orders 3 and 2. It provides static member functions to create the appropriate stepper, controller, and sampler for the RK23 method. The make_stepper function returns an instance of RK23Stepper, which implements the RK23 integration scheme. The make_controller function returns an AdaptiveController with the specified tolerances and time step bounds. The make_sampler function returns a BasicSampler that will be used to store the results of the integration at each time step.
 * 
 * We remind the reader that the RK23 method is a widely used integration scheme that provides good accuracy for non-stiff problems. It is more computationally expensive than lower-order methods but offers a good balance between accuracy and computational effort.
 * The embedded RK23 stage and high-order update are
 * @f[
 * k_i=f\left(t_n+c_i h,\;y_n+h\sum_{j=1}^{i-1}a_{ij}k_j\right),
 * @f]
 * @f[
 * y_{n+1}=y_n+h\sum_{i=1}^{3}b_i^{\mathrm{high}}k_i.
 * @f]
 * The FSAL stage and lower-order solution are
 * @f[
 * k_{\mathrm{FSAL}}=f(t_n+h,y_{n+1}),\qquad
 * y_{n+1}^{\mathrm{low}}=y_n+h\left(\sum_{i=1}^{3}b_i^{\mathrm{low}}k_i
 * +b_{\mathrm{FSAL}}^{\mathrm{low}}k_{\mathrm{FSAL}}\right).
 * @f]
 * The coefficients are defined by `RK23Tableau`.
 */
struct RK23 {
    template<typename P> static auto make_stepper(const P&) { return RK23Stepper<P>{}; }
    static auto make_controller(const Options& o) {
        return AdaptiveController{o.dt, o.rtol, o.atol, o.dt_min, o.dt_max, 3, o.pi_kp, o.pi_ki};
    }
    template<typename S> static auto make_sampler(const Options&) { return BasicSampler<S>{}; }
};

/** @brief Tag struct for the RK45 method.
 * 
 * This struct serves as a tag for the RK45 method, which is a 6-stage embedded Runge-Kutta method of orders 5 and 4. It provides static member functions to create the appropriate stepper, controller, and sampler for the RK45 method. The make_stepper function returns an instance of RK45Stepper, which implements the RK45 integration scheme. The make_controller function returns an AdaptiveController with the specified tolerances and time step bounds. The make_sampler function returns a BasicSampler that will be used to store the results of the integration at each time step.
 * 
 * We remind the reader that the RK45 method is a widely used integration scheme that provides good accuracy for non-stiff problems. It is more computationally expensive than lower-order methods but offers a good balance between accuracy and computational effort.
 * The Dormand–Prince stage and high-order update are
 * @f[
 * k_i=f\left(t_n+c_i h,\;y_n+h\sum_{j=1}^{i-1}a_{ij}k_j\right),
 * \qquad i=1,\ldots,6,
 * @f]
 * @f[
 * y_{n+1}=y_n+h\sum_{i=1}^{6}b_i^{\mathrm{high}}k_i.
 * @f]
 * The FSAL stage and embedded lower-order solution are
 * @f[
 * k_{\mathrm{FSAL}}=f(t_n+h,y_{n+1}),\qquad
 * y_{n+1}^{\mathrm{low}}=y_n+h\left(\sum_{i=1}^{6}b_i^{\mathrm{low}}k_i
 * +b_{\mathrm{FSAL}}^{\mathrm{low}}k_{\mathrm{FSAL}}\right).
 * @f]
 * The coefficients are defined by `RK45Tableau`.
 */
struct RK45 {
    template<typename P> static auto make_stepper(const P&) { return RK45Stepper<P>{}; }
    static auto make_controller(const Options& o) {
        return AdaptiveController{o.dt, o.rtol, o.atol, o.dt_min, o.dt_max, 5, o.pi_kp, o.pi_ki};
    }
    template<typename S> static auto make_sampler(const Options&) { return BasicSampler<S>{}; }
};

// ─── Variantes avec t_eval (dense output) ────────────────────────────────────

/** @brief Tag struct for the RK23 method with dense output.
 * 
 * This struct serves as a tag for the RK23 method with dense output, which is a 3-stage embedded Runge-Kutta method of orders 3 and 2. It provides static member functions to create the appropriate stepper, controller, and sampler for the RK23 method with dense output.
 * 
 * We remind the reader that the RK23 method is a widely used integration scheme that provides good accuracy for non-stiff problems. It is more computationally expensive than lower-order methods but offers a good balance between accuracy and computational effort.
 * The embedded RK23 stage and high-order update are
 * @f[
 * k_i=f\left(t_n+c_i h,\;y_n+h\sum_{j=1}^{i-1}a_{ij}k_j\right),
 * @f]
 * @f[
 * y_{n+1}=y_n+h\sum_{i=1}^{3}b_i^{\mathrm{high}}k_i.
 * @f]
 * The FSAL stage and lower-order solution are
 * @f[
 * k_{\mathrm{FSAL}}=f(t_n+h,y_{n+1}),\qquad
 * y_{n+1}^{\mathrm{low}}=y_n+h\left(\sum_{i=1}^{3}b_i^{\mathrm{low}}k_i
 * +b_{\mathrm{FSAL}}^{\mathrm{low}}k_{\mathrm{FSAL}}\right).
 * @f]
 * The coefficients are defined by `RK23Tableau`.
 * 
 * Dense output is provided by `RK23DenseOutput` for @f$ t @f$ between @f$ t_n @f$ and @f$ t_n+h @f$.
 * Its polynomial is defined by `RK23DenseOutput::operator()`; the stage equations are the same as for `RK23`.
 */
struct RK23Dense {
    template<typename P> static auto make_stepper(const P&) { return RK23Stepper<P>{}; }
    static auto make_controller(const Options& o) {
        return AdaptiveController{o.dt, o.rtol, o.atol, o.dt_min, o.dt_max, 3, o.pi_kp, o.pi_ki};
    }
    template<typename S> static auto make_sampler(const Options& o) {
        return TEvalSampler<S>{o.t_eval};
    }
};

/** @brief Tag struct for the RK45 method with dense output.
 * 
 * This struct serves as a tag for the RK45 method with dense output, which is a 6-stage embedded Runge-Kutta method of orders 5 and 4. It provides static member functions to create the appropriate stepper, controller, and sampler for the RK45 method with dense output.
 * 
 * We remind the reader that the RK45 method is a widely used integration scheme that provides good accuracy for non-stiff problems. It is more computationally expensive than lower-order methods but offers a good balance between accuracy and computational effort.
 * The Dormand–Prince stage and high-order update are
 * @f[
 * k_i=f\left(t_n+c_i h,\;y_n+h\sum_{j=1}^{i-1}a_{ij}k_j\right),
 * \qquad i=1,\ldots,6,
 * @f]
 * @f[
 * y_{n+1}=y_n+h\sum_{i=1}^{6}b_i^{\mathrm{high}}k_i.
 * @f]
 * The FSAL stage and embedded lower-order solution are
 * @f[
 * k_{\mathrm{FSAL}}=f(t_n+h,y_{n+1}),\qquad
 * y_{n+1}^{\mathrm{low}}=y_n+h\left(\sum_{i=1}^{6}b_i^{\mathrm{low}}k_i
 * +b_{\mathrm{FSAL}}^{\mathrm{low}}k_{\mathrm{FSAL}}\right).
 * @f]
 * The coefficients are defined by `RK45Tableau`.
 * 
 * Dense output is provided by `RK45DenseOutput` for @f$ t @f$ between @f$ t_n @f$ and @f$ t_n+h @f$.
 * Its polynomial is defined by `RK45DenseOutput::operator()`; the stage equations and
 * coefficients are the same as for `RK45`.
 */
struct RK45Dense {
    template<typename P> static auto make_stepper(const P&) { return RK45Stepper<P>{}; }
    static auto make_controller(const Options& o) {
        return AdaptiveController{o.dt, o.rtol, o.atol, o.dt_min, o.dt_max, 5, o.pi_kp, o.pi_ki};
    }
    template<typename S> static auto make_sampler(const Options& o) {
        return TEvalSampler<S>{o.t_eval};
    }
};

struct DOP853 {
    template<typename P> static auto make_stepper(const P&) { return Dop853Stepper<P>{}; }
    static auto make_controller(const Options& o) {
        return AdaptiveController{o.dt, o.rtol, o.atol, o.dt_min, o.dt_max, 8, o.pi_kp, o.pi_ki};
    }
    template<typename S> static auto make_sampler(const Options&) { return BasicSampler<S>{}; }

};

struct DOP853Dense {
    template<typename P> static auto make_stepper(const P&) { return Dop853Stepper<P>{}; }
    static auto make_controller(const Options& o) {
        return AdaptiveController{o.dt, o.rtol, o.atol, o.dt_min, o.dt_max, 8, o.pi_kp, o.pi_ki};
    }
    template<typename S> static auto make_sampler(const Options& o) {
        return TEvalSampler<S>{o.t_eval};
    }
};

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
struct BDF {
    template<typename P> static auto make_stepper(const P&) {return BDFStepper<P>{};}
    static auto make_controller(const Options& o) {
        return AdaptiveController{o.dt,o.rtol,o.atol,o.dt_min,o.dt_max,2,o.pi_kp,o.pi_ki};
    }
    template<typename S> static auto make_sampler(const Options&) {return BasicSampler<S>{};}
};
struct BDFDense : BDF {
    template<typename S> static auto make_sampler(const Options& o) {return TEvalSampler<S>{o.t_eval};}
};
struct Rosenbrock {
    template<typename P> static auto make_stepper(const P&) {return RosenbrockStepper<P>{};}
    static auto make_controller(const Options& o) {
        return AdaptiveController{o.dt,o.rtol,o.atol,o.dt_min,o.dt_max,2,o.pi_kp,o.pi_ki};
    }
    template<typename S> static auto make_sampler(const Options&) {return BasicSampler<S>{};}
};
struct RosenbrockDense : Rosenbrock {
    template<typename S> static auto make_sampler(const Options& o) {return TEvalSampler<S>{o.t_eval};}
};
struct RadauIIA {
    template<typename P> static auto make_stepper(const P&) { return RadauIIAStepper<P>{}; }
    static auto make_controller(const Options& o) {
        return AdaptiveController{o.dt,o.rtol,o.atol,o.dt_min,o.dt_max,4,o.pi_kp,o.pi_ki};
    }
    template<typename S> static auto make_sampler(const Options&) { return BasicSampler<S>{}; }
};
struct RadauIIADense : RadauIIA {
    template<typename S> static auto make_sampler(const Options& o) { return TEvalSampler<S>{o.t_eval}; }
};
#endif

struct Verlet {
    template<typename P> static auto make_stepper(const P&)      { return VelocityVerletStepper<P>{}; }
    static auto make_controller(const Options& o)                 { return FixedController{o.dt}; }
    template<typename S> static auto make_sampler(const Options&) { return BasicSampler<S>{}; }
};

struct Yoshida {
    template<typename P> static auto make_stepper(const P&)      { return YoshidaStepper<P>{}; }
    static auto make_controller(const Options& o)                 { return FixedController{o.dt}; }
    template<typename S> static auto make_sampler(const Options&) { return BasicSampler<S>{}; }
};

template<typename T>
struct is_symplectic : std::false_type {};

template<>
struct is_symplectic<Verlet> : std::true_type {};

template<>
struct is_symplectic<Yoshida> : std::true_type {};

template<typename T>
inline constexpr bool is_symplectic_v = is_symplectic<T>::value;

// ════════════════════════════════════════════════════════════════════════════
// API principale
// ════════════════════════════════════════════════════════════════════════════

// ─── Helper : construit un ODEProblem<AugmentedState<S>> ─────────────────────
// Unifie la réduction pour SecondOrderODEProblem et SeparableODEProblem.

template<typename Problem>
auto make_aug_problem(const Problem& prob)
{
    using S   = typename Problem::state_type;
    using Aug = AugmentedState<S>;

    if constexpr (is_separable_v<Problem>) {
        // z' = {v, accel(x)} — accel ne dépend pas de t
        return make_problem(
            [&prob](double /*t*/, const Aug& z) -> Aug {
                return { z.yp, prob.accel(z.y) };
            },
            prob.t0, Aug{prob.y0, prob.v0}
        );
    } else {
        // z' = {y', f(t, y, y')}
        return make_problem(
            [&prob](double t, const Aug& z) -> Aug {
                return { z.yp, prob.f(t, z.y, z.yp) };
            },
            prob.t0, Aug{prob.y0, prob.yp0}
        );
    }
}

namespace events {

template<typename Problem>
struct event_state {
    using type = typename Problem::state_type;
};

template<typename S, typename F>
struct event_state<SecondOrderODEProblem<S, F>> {
    using type = AugmentedState<S>;
};

template<typename S, typename A>
struct event_state<SeparableODEProblem<S, A>> {
    using type = AugmentedState<S>;
};

template<typename Problem>
using event_state_t = typename event_state<Problem>::type;

} // namespace events

// ─── solve_ivp ───────────────────────────────────────────────────────────────

namespace events {

template<typename Problem, typename Method,
         typename EventState = typename Problem::state_type>
auto solve_ivp_impl(const Problem& prob, Method, Options opts = {},
                    const std::vector<Event<EventState>>* events = nullptr)
{
    using State = typename Problem::state_type;
    auto invalid = [](const char* message) {
        Solution<inner_state_t<State>> sol;
        sol.success = false;
        sol.message = message;
        return sol;
    };

    if (!std::isfinite(opts.rtol) || !std::isfinite(opts.atol) ||
        opts.rtol < 0.0 || opts.atol < 0.0)
        return invalid("Invalid tolerances");
    if (!std::isfinite(opts.pi_kp) || !std::isfinite(opts.pi_ki) ||
        opts.pi_kp < 0.0 || opts.pi_ki < 0.0)
        return invalid("Invalid PI controller gains");
    if (!std::isfinite(opts.dt) || opts.dt == 0.0)
        return invalid("Invalid time step");
    if (!std::isfinite(opts.dt_min) || opts.dt_min < 0.0 ||
        !std::isfinite(opts.dt_max) || opts.dt_max <= 0.0 ||
        opts.dt_max < opts.dt_min)
        return invalid("Invalid step bounds");
    if (!std::isfinite(prob.t0) || !std::isfinite(opts.t_end))
        return invalid("Invalid integration epochs");
    if ((opts.t_end > prob.t0 && opts.dt < 0.0) ||
        (opts.t_end < prob.t0 && opts.dt > 0.0))
        return invalid("Invalid time step");

    const double direction = (opts.t_end >= prob.t0) ? 1.0 : -1.0;
    for (std::size_t i = 0; i < opts.t_eval.size(); ++i) {
        const double epoch = opts.t_eval[i];
        if (!std::isfinite(epoch))
            return invalid("Invalid sampling epoch");
        if (i > 0 && direction * (epoch - opts.t_eval[i - 1]) < 0.0)
            return invalid("Sampling epochs not sorted");
        if ((direction > 0.0 && (epoch < prob.t0 || epoch > opts.t_end)) ||
            (direction < 0.0 && (epoch > prob.t0 || epoch < opts.t_end)))
            return invalid("Sampling epochs out of bounds");
    }

    // if constexpr (is_separable_v<Problem> && is_symplectic_v<Method>) {
    //     // ── Symplectique : passe directement, le stepper exploite (x, v) ────
    //     using S   = typename Problem::state_type;
    //     using Aug = AugmentedState<S>;

    //     auto stepper    = Method::template make_stepper<Problem>(prob);
    //     auto controller = Method::make_controller(opts);
    //     auto sampler    = Method::template make_sampler<Aug>(opts);

    //     return integrate(prob, stepper, controller, sampler,
    //                      opts.t_end, opts.max_steps);

    // } else 
    if constexpr (is_symplectic_v<Method> && !is_separable_v<Problem>) {
        return invalid("Symplectic steppers require a separable problem");
    } else if constexpr (is_separable_v<Problem> || is_second_order_v<Problem>) {
        // ── Séparable classique ou second ordre : réduction vers AugmentedState
        using S   = typename Problem::state_type;
        using Aug = AugmentedState<S>;

        auto aug_prob   = make_aug_problem(prob);
        auto stepper    = Method::template make_stepper<decltype(aug_prob)>(aug_prob);
        auto controller = Method::make_controller(opts);
        auto sampler    = Method::template make_sampler<Aug>(opts);

        if constexpr (std::is_same_v<EventState, ode::events::event_state_t<Problem>>) {
            return integrate(aug_prob, stepper, controller, sampler,
                             opts.t_end, opts.max_steps, events);
        } else {
            return integrate(aug_prob, stepper, controller, sampler,
                             opts.t_end, opts.max_steps);
        }

    } else {
        // ── Premier ordre standard ────────────────────────────────────────────
        using S = typename Problem::state_type;

        auto stepper    = Method::template make_stepper<Problem>(prob);
        auto controller = Method::make_controller(opts);
        auto sampler    = Method::template make_sampler<S>(opts);

        if constexpr (std::is_same_v<EventState, ode::events::event_state_t<Problem>>) {
            return integrate(prob, stepper, controller, sampler,
                             opts.t_end, opts.max_steps, events);
        } else {
            return integrate(prob, stepper, controller, sampler,
                             opts.t_end, opts.max_steps);
        }
    }
}

} // namespace events

template<typename Problem, typename Method>
auto solve_ivp(const Problem& prob, Method method, Options opts = {})
{
    return ode::events::solve_ivp_impl<Problem, Method, typename Problem::state_type>(
        prob, method, opts, nullptr);
}

template<typename Problem, typename Method, typename EventState>
    requires std::is_same_v<EventState, ode::events::event_state_t<Problem>>
auto solve_ivp(const Problem& prob, Method method, Options opts,
               const std::vector<Event<EventState>>& events)
{
    return ode::events::solve_ivp_impl(prob, method, opts, &events);
}

} // namespace ode
