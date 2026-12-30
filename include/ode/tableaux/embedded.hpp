#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include "ode/concept_api.hpp"
#include "ode/steppers/butcher.hpp"

namespace ode {

// -----------------------------------------------------------------------------
// Default embedded RK error = single state difference (RK23/RK45)
// -----------------------------------------------------------------------------
template<StateType State>
struct DefaultErrorNorm {
    State err;
    State y;
    State y_next;
    DefaultErrorNorm() = delete;
    DefaultErrorNorm(const State & err_, const State& y_, const State& y_next_) : err(err_), y(y_), y_next(y_next_) {};

    double operator()(double atol,
                      double rtol) const
    {
        double sum = 0.0;
        std::size_t n = state_size(err);

        for (std::size_t i = 0; i < n; ++i) {
            double sc = atol + rtol * std::max(std::abs(state_at(y, i)), std::abs(state_at(y_next, i)));
            double e  = state_at(err, i) / sc;
            sum += e * e;
        }

        return std::sqrt(sum / static_cast<double>(n));
    }
};
// ─────────────────────────────────────────────────────────────────────────────
// RK23 Bogacki–Shampine
// ─────────────────────────────────────────────────────────────────────────────

/**
 * @brief Dense output for RK23 Bogacki–Shampine method.
 * 
 * For @f$ h=\Delta t @f$ and @f$ \theta=(t-t_0)/h @f$, the RK23 dense output is
 * @f[
 * y(t)=(1-\theta)y_0+\theta y_1
 * +\theta(\theta-1)\left[(1-2\theta)(y_1-y_0)
 * +(\theta-1)h k_1+\theta h k_4\right],
 * @f]
 * where @f$ k_4 @f$ is the FSAL stage and @f$ t @f$ lies between @f$ t_0 @f$ and @f$ t_0+h @f$.
 * 
 * @tparam State State type.
 * 
 */
template<StateType State>
struct RK23DenseOutput {
    State y0, y1, k1, k4;
    double t0, dt;

    State operator()(double t) const {
                double th = (t - t0) / dt;
                return (1.0 - th) * y0 + th * y1
                     + th * (th - 1.0) * (
                           (1.0 - 2.0 * th) * (y1 - y0)
                         + (th - 1.0) * dt * k1
                         + th * dt * k4
                       );
            }
    template<std::size_t N>
    static auto make(const State& y0,
                     const State& y1,
                     const std::array<State, N>& k,
                     const State& k4,
                     double t0,
                     double dt) {
        return RK23DenseOutput{y0, y1, k[0], k4, t0, dt};
    }
};

/**
 * @brief Butcher tableau for the RK23 Bogacki–Shampine method.
 * 
 * This tableau defines the coefficients for the RK23 method, which is a 3-stage embedded Runge-Kutta method of orders 3 and 2. It has the following properties:
 * - FSAL (First Same As Last): The last stage of the current step is the first stage of the next step, which can save one function evaluation per step.
 * - Embedded: It provides both a second-order solution (y_low) and a third-order solution (y_high) for error estimation and adaptive time-stepping.
 * - The low-order solution includes a contribution from the FSAL stage if fsal_embedded is true, which can improve the accuracy of the error estimate
 * 
 * The tableau is defined as follows:
 * - c: The time points for the stages.
 * - a: The coefficients for the intermediate stages.
 * - b_high: The coefficients for the high-order solution (order 3).
 * - b_low: The coefficients for the low-order solution (order 2).
 * 
 * The RK23 method is particularly efficient for problems where a moderate accuracy is sufficient and where the cost of function evaluations is significant, as it allows for adaptive time-stepping with a good balance between accuracy and computational effort.
 * With @f$ h=\Delta t @f$, the stages are
 * @f[
 * k_1=f(t,y),\qquad
 * k_2=f\left(t+\frac{h}{2},y+\frac{h}{2}k_1\right),\qquad
 * k_3=f\left(t+\frac{3h}{4},y+\frac{3h}{4}k_2\right).
 * @f]
 * The high-order solution and FSAL stage are
 * @f[
 * y_{\mathrm{high}}=y+h\left(\frac{2}{9}k_1+\frac{1}{3}k_2+\frac{4}{9}k_3\right),
 * \qquad k_4=f(t+h,y_{\mathrm{high}}).
 * @f]
 * The embedded lower-order solution is
 * @f[
 * y_{\mathrm{low}}=y+h\left(\frac{7}{24}k_1+\frac{1}{4}k_2
 * +\frac{1}{3}k_3+\frac{1}{8}k_4\right).
 * @f]
 *  
 */
template <StateType State>
struct RK23Tableau : ButcherTableau<RK23Tableau<State>, 3> {
    using error_type = DefaultErrorNorm<State>;
    using dense_type = RK23DenseOutput<State>;
    static constexpr bool fsal = true;
    static constexpr bool fsal_embedded = true;
    static constexpr double b_low_fsal = 1.0 / 8.0;
    static constexpr std::size_t stages = 3;

    static constexpr std::array<double, stages> c = {
        0.0, 0.5, 0.75
    };

    static constexpr std::array<std::array<double, stages>, stages> a = {{
        {{0.0, 0.0, 0.0}},
        {{0.5, 0.0, 0.0}},
        {{0.0, 0.75, 0.0}}
    }};

    static constexpr std::array<double, stages> b_high = {
        2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0
    };

    static constexpr std::array<double, stages> b_low = {
        7.0 / 24.0, 1.0 / 4.0, 1.0 / 3.0
    };

    template<std::size_t N>
    static error_type compute_error(const State& y,
                                const State& y_high,
                                const std::array<State, N>& k,
                                const State& k_fsal,
                                double dt)
    {
        State y_low = y;

        for (std::size_t i = 0; i < stages; ++i)
            y_low = y_low + dt * b_low[i] * k[i];

        if constexpr (fsal_embedded)
            y_low = y_low + dt * b_low_fsal * k_fsal;

        return DefaultErrorNorm<State>(y_high - y_low, y, y_high);
    }

template<typename Problem, std::size_t N>
    static dense_type make_dense(
        const Problem& prob,
        double t,
        const State& y,
        const State& y_next,
        double dt,
        const std::array<State, N>& k,
        const State& k_fsal)
    {
return {y, y_next, k[0], k_fsal, t, dt};
}
};

// ─────────────────────────────────────────────────────────────────────────────
// RK45 Dormand–Prince
// ─────────────────────────────────────────────────────────────────────────────

/** @brief Dense output for RK45 Dormand–Prince method.
 * 
 * For @f$ h=\Delta t @f$ and @f$ \theta=(t-t_0)/h @f$, the RK45 dense output is
 * @f[
 * y(t)=y_0+h\theta\,P(\theta),
 * @f]
 * for @f$ t @f$ between @f$ t_0 @f$ and @f$ t_0+h @f$, where
 * @f[
 * \begin{aligned}
 * P(\theta)={}&k_1\left(1-\frac{183}{64}\theta+\frac{37}{12}\theta^2-\frac{145}{128}\theta^3\right)\\
 * &+k_3\left(\frac{1500}{371}\theta-\frac{1000}{159}\theta^2+\frac{1000}{371}\theta^3\right)\\
 * &+k_4\left(-\frac{125}{32}\theta+\frac{125}{12}\theta^2-\frac{375}{64}\theta^3\right)\\
 * &+k_5\left(\frac{9477}{3392}\theta-\frac{729}{106}\theta^2+\frac{25515}{6784}\theta^3\right)\\
 * &+k_6\left(-\frac{11}{7}\theta+\frac{11}{3}\theta^2-\frac{55}{28}\theta^3\right).
 * \end{aligned}
 * @f]
 * 
 *  @tparam State State type.
 */
template<StateType State>
struct RK45DenseOutput {
    State y0, k1, k3, k4, k5, k6;
    double t0, dt;

    State operator()(double t) const {
        double th  = (t - t0) / dt;
        double th2 = th * th;
        double th3 = th2 * th;

        return y0 + dt * th * (
            k1 * (1.0
                    - (183.0/64.0)*th
                    + (37.0/12.0)*th2
                    - (145.0/128.0)*th3)
            + k3 * ((1500.0/371.0)*th
                    - (1000.0/159.0)*th2
                    + (1000.0/371.0)*th3)
            + k4 * (-(125.0/32.0)*th
                    + (125.0/12.0)*th2
                    - (375.0/64.0)*th3)
            + k5 * ((9477.0/3392.0)*th
                    - (729.0/106.0)*th2
                    + (25515.0/6784.0)*th3)
            + k6 * (-(11.0/7.0)*th
                    + (11.0/3.0)*th2
                    - (55.0/28.0)*th3)
        );
    }

    template<std::size_t N>
    static auto make(const State& y0,
                     const State&,
                     const std::array<State, N>& k,
                     const State&,
                     double t0,
                     double dt) {
        return RK45DenseOutput{y0, k[0], k[2], k[3], k[4], k[5], t0, dt};
    }
};

/** @brief Tableau for RK45 Dormand–Prince method.
 * 
 * This tableau defines the coefficients for the RK45 method, which is a 6-stage embedded Runge-Kutta method of orders 5 and 4. It has the following properties:
 * - FSAL (First Same As Last): The last stage of the current step is the first stage of the next step, which can save one function evaluation per step.
 * - Embedded: It provides both a fifth-order solution (y_high) and a fourth-order solution (y_low) for error estimation and adaptive time-stepping.
 * - The low-order solution includes a contribution from the FSAL stage if fsal_embedded is true, which can improve the accuracy of the error estimate
 * 
 * The tableau is defined as follows:
 * - c: The time points for the stages.
 * - a: The coefficients for the intermediate stages.
 * - b_high: The coefficients for the high-order solution (order 5).
 * - b_low: The coefficients for the low-order solution (order 4).
 * 
 * The RK45 method is particularly efficient for problems where a high accuracy is required and where the cost of function evaluations is significant, as it allows for adaptive time-stepping with a good balance between accuracy and computational effort.
 * With @f$ h=\Delta t @f$, the stages use
 * @f[
 * k_i=f\left(t+c_i h,\;y+h\sum_{j=1}^{i-1}a_{ij}k_j\right),
 * \qquad i=1,\ldots,6.
 * @f]
 * The non-zero Butcher coefficients are
 * @f[
 * \begin{aligned}
 * c={}&\left(0,\frac15,\frac3{10},\frac45,\frac89,1\right),\\
 * a_{21}={}&\frac15,\\
 * a_{31}={}&\frac3{40},\quad a_{32}=\frac9{40},\\
 * a_{41}={}&\frac{44}{45},\quad a_{42}=-\frac{56}{15},\quad a_{43}=\frac{32}{9},\\
 * a_{51}={}&\frac{19372}{6561},\quad a_{52}=-\frac{25360}{2187},\quad
 * a_{53}=\frac{64448}{6561},\quad a_{54}=-\frac{212}{729},\\
 * a_{61}={}&\frac{9017}{3168},\quad a_{62}=-\frac{355}{33},\quad
 * a_{63}=\frac{46732}{5247},\quad a_{64}=\frac{49}{176},\quad a_{65}=-\frac{5103}{18656}.
 * \end{aligned}
 * @f]
 * Unlisted coefficients are zero. The high-order solution and FSAL stage are
 * @f[
 * y_{\mathrm{high}}=y+h\left(\frac{35}{384}k_1+\frac{500}{1113}k_3
 * +\frac{125}{192}k_4-\frac{2187}{6784}k_5+\frac{11}{84}k_6\right),
 * \qquad k_{\mathrm{FSAL}}=f(t+h,y_{\mathrm{high}}).
 * @f]
 * The embedded lower-order solution is
 * @f[
 * y_{\mathrm{low}}=y+h\left(\frac{5179}{57600}k_1+\frac{7571}{16695}k_3
 * +\frac{393}{640}k_4-\frac{92097}{339200}k_5+\frac{187}{2100}k_6
 * +\frac{1}{40}k_{\mathrm{FSAL}}\right).
 * @f]
 *  
 * 
 *  @tparam State State type.
 */
template <StateType State>
struct RK45Tableau : ButcherTableau<RK45Tableau<State>, 6> {
    using error_type = DefaultErrorNorm<State>;
    using dense_type = RK45DenseOutput<State>;
    static constexpr bool fsal = true;
    static constexpr bool fsal_embedded = true;
    static constexpr double b_low_fsal = 1.0 / 40.0;
    static constexpr std::size_t stages = 6;

    static constexpr std::array<double, stages> c = {
        0.0,
        1.0/5.0,
        3.0/10.0,
        4.0/5.0,
        8.0/9.0,
        1.0
    };

    static constexpr std::array<std::array<double, stages>, stages> a = {{
        {{0,0,0,0,0,0}},
        {{1.0/5.0,0,0,0,0,0}},
        {{3.0/40.0,9.0/40.0,0,0,0,0}},
        {{44.0/45.0,-56.0/15.0,32.0/9.0,0,0,0}},
        {{19372.0/6561.0,-25360.0/2187.0,64448.0/6561.0,-212.0/729.0,0,0}},
        {{9017.0/3168.0,-355.0/33.0,46732.0/5247.0,49.0/176.0,-5103.0/18656.0,0}}
    }};

    static constexpr std::array<double, stages> b_high = {
        35.0/384.0,
        0.0,
        500.0/1113.0,
        125.0/192.0,
        -2187.0/6784.0,
        11.0/84.0
    };

    static constexpr std::array<double, stages> b_low = {
        5179.0/57600.0,
        0.0,
        7571.0/16695.0,
        393.0/640.0,
        -92097.0/339200.0,
        187.0/2100.0
    };

    template<std::size_t N>
    static error_type compute_error(const State& y,
                                const State& y_high,
                                const std::array<State, N>& k,
                                const State& k_fsal,
                                double dt)
    {
        State y_low = y;

        for (std::size_t i = 0; i < stages; ++i)
            y_low = y_low + dt * b_low[i] * k[i];

        if constexpr (fsal_embedded)
            y_low = y_low + dt * b_low_fsal * k_fsal;

        return DefaultErrorNorm<State>(y_high - y_low, y, y_high);
    }

    template<typename Problem, std::size_t N>
    static dense_type make_dense(
        const Problem& prob,
        double t,
        const State& y,
        const State& y_next,
        double dt,
        const std::array<State, N>& k,
        const State&)
    {
return RK45DenseOutput{y, k[0], k[2], k[3], k[4], k[5], t, dt};
}

};

} // namespace ode
