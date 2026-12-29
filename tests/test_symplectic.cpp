#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <algorithm>
#include <cmath>
#include <limits>

#include "test_problems.hpp"
#include "ode.hpp"

using namespace ode;
using namespace ode::test;
using Catch::Matchers::WithinAbs;

// ════════════════════════════════════════════════════════════════════════════
// Tests Velocity Verlet
// ════════════════════════════════════════════════════════════════════════════

TEST_CASE("Verlet - harmonic oscillator : return to initial conditions after one period", "[verlet][oscillator]")
{
    // x'' = -ω²x, x(0)=1, x'(0)=0  →  x(t) = cos(t), T = 2π
    auto prob = make_separable(
        [](const double& x) { return -x; },  // a(x) = -x, ω=1
        1.0, 0.0, 0.0
    );

    Options opts;
    opts.t_end = 2.0 * M_PI;
    opts.dt    = 1e-3;

    auto sol = solve_ivp(prob, Verlet{}, opts);

    CHECK_THAT(sol.y.back(), WithinAbs(1.0, 1e-5));
}

TEST_CASE("Verlet - energy conservation (harmonic oscillator)", "[verlet][energy]")
{
    // E = 0.5*v² + 0.5*x² = 0.5 (constante pour ω=1, x0=1, v0=0)
    // Verlet est symplectique → E oscille mais ne dérive pas séculairement

    auto accel = [](const double& x) { return -x; };
    auto prob  = make_separable(accel, 1.0, 0.0, 0.0);
    auto aug_prob = make_aug_problem(prob);  // pour utiliser VelocityVerletStepper

     // Intégration manuelle pour avoir accès à x ET v à chaque pas
     VelocityVerletStepper<decltype(aug_prob)> stepper;
     double t = 0.0, x = 1.0, v = 0.0;
     double dt = 1e-2;
     double E0 = 0.5*(v*v + x*x);

     double E_max_drift = 0.0;
     for (int i = 0; i < 10000; ++i) {  // 100 périodes
         auto res = stepper.step(aug_prob, t, {x, v}, dt);
         t += dt;
         x = res.y.y;
         v = res.y.yp;
         double E = 0.5*(v*v + x*x);
         E_max_drift = std::max(E_max_drift, std::abs(E - E0));
     }

    // Énergie bornée (pas de dérive séculaire pour un intégrateur symplectique)
    CHECK(E_max_drift < 1e-4);
}

TEST_CASE("Verlet - Kepler circular orbit : energy conservation", "[verlet][kepler]")
{
    // r0 = (1,0), v0 = (0,1) → orbite circulaire, E = -0.5
    auto prob = make_separable(
        KeplerAccel{},
        Vec2{1.0, 0.0},
        Vec2{0.0, 1.0},
        0.0
    );

    auto aug_prob = make_aug_problem(prob);  // pour utiliser VelocityVerletStepper

     // Intégration manuelle pour avoir accès à r ET v à chaque pas
     VelocityVerletStepper<decltype(aug_prob)> stepper;
     Vec2   r{1.0, 0.0}, v{0.0, 1.0};
     double t = 0.0;
     double dt = 1e-3;
     double E0 = kepler_energy(r, v);  // = -0.5

     double E_max_drift = 0.0;
     for (int i = 0; i < 10000; ++i) {  // ~10 orbites
         auto res = stepper.step(aug_prob, t, {r, v}, dt);
         t += dt;
         r = res.y.y;
         v = res.y.yp;
         double E = kepler_energy(r, v);
         E_max_drift = std::max(E_max_drift, std::abs(E - E0));
     }

    // Énergie bornée sur 10 orbites
    CHECK(E_max_drift < 1e-3);
}

TEST_CASE("Verlet - Kepler : return to initial position after one orbit", "[verlet][kepler]")
{
    auto prob = make_separable(
        KeplerAccel{},
        Vec2{1.0, 0.0},
        Vec2{0.0, 1.0},
        0.0
    );

    auto aug_prob = make_aug_problem(prob);  // pour utiliser VelocityVerletStepper

    Options opts;
    opts.t_end = 2.0 * M_PI;
    opts.dt    = 1e-4;

    // Intégration manuelle
    VelocityVerletStepper<decltype(aug_prob)> stepper;
    Vec2   r{1.0, 0.0}, v{0.0, 1.0};
    double t = 0.0;

    while (t < opts.t_end - opts.dt/2.0) {
        double step = std::min(opts.dt, opts.t_end - t);
        auto res = stepper.step(aug_prob, t, {r, v}, step);
        t += step;
        r = res.y.y;
        v = res.y.yp;
    }

    CHECK_THAT(r.x, WithinAbs(1.0, 1e-4));
    CHECK_THAT(r.y, WithinAbs(0.0, 1e-4));
}

TEST_CASE("Verlet - order 2 : convergence on harmonic oscillator", "[verlet][convergence]")
{
    auto accel = [](const double& x) { return -x; };
    auto prob  = make_separable(accel, 1.0, 0.0, 0.0);
    auto aug_prob = make_aug_problem(prob);  // pour utiliser VelocityVerletStepper

    double t_end = 1.0;   // non-commensurable pour forcer un vrai dernier pas tronqué
    double exact = std::cos(t_end);

    auto integrate_verlet = [&](double dt) {
        VelocityVerletStepper<decltype(aug_prob)> stepper;
        double t = 0.0, x = 1.0, v = 0.0;
        while (t < t_end) {
            double step = std::min(dt, t_end - t);
            if (step < 1e-14) break;
            auto res = stepper.step(aug_prob, t, {x, v}, step);
            t += step; x = res.y.y; v = res.y.yp;
        }
        return x;
    };

    double err_h  = std::abs(integrate_verlet(1e-2) - exact);
    double err_h2 = std::abs(integrate_verlet(5e-3) - exact);
    double order  = std::log(err_h / err_h2) / std::log(2.0);

    CHECK(order > 1.8);
    CHECK(order < 2.2);
}

TEST_CASE("Verlet - rejects incompatible problem types", "[verlet][validation]")
{
    Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;

    SECTION("first-order problem")
    {
        auto prob = make_problem([](double, double y) { return -y; }, 0.0, 1.0);
        auto sol = solve_ivp(prob, Verlet{}, opts);

        CHECK_FALSE(sol.success);
        CHECK(sol.message == "Symplectic steppers require a separable problem");
        CHECK(sol.y.empty());
    }

    SECTION("general second-order problem")
    {
        auto prob = make_second_order_problem(
            [](double, const double& y, const double& v) { return -y - v; },
            0.0, 1.0, 0.0
        );
        auto sol = solve_ivp(prob, Verlet{}, opts);

        CHECK_FALSE(sol.success);
        CHECK(sol.message == "Symplectic steppers require a separable problem");
        CHECK(sol.y.empty());
    }
}

TEST_CASE("Verlet - long-term harmonic invariants remain bounded", "[verlet][energy][long-term]")
{
    auto prob = make_separable([](const double& x) { return -x; }, 1.0, 0.0, 0.0);
    auto aug_prob = make_aug_problem(prob);
    VelocityVerletStepper<decltype(aug_prob)> stepper;

    double t = 0.0, x = 1.0, v = 0.0, dt = 0.01;
    const double initial_energy = 0.5 * (x * x + v * v);
    double max_energy_drift = 0.0;
    double max_radius = 0.0;

    for (int i = 0; i < 1000000; ++i) {
        auto result = stepper.step(aug_prob, t, {x, v}, dt);
        t += dt;
        x = result.y.y;
        v = result.y.yp;
        const double energy = 0.5 * (x * x + v * v);
        max_energy_drift = std::max(max_energy_drift, std::abs(energy - initial_energy));
        max_radius = std::max(max_radius, std::abs(x));
    }

    CHECK(max_energy_drift < 2e-5);
    CHECK(max_radius <= 1.0 + 1e-10);
}

TEST_CASE("Verlet - Kepler angular momentum remains bounded", "[verlet][kepler][invariant]")
{
    auto prob = make_separable(KeplerAccel{}, Vec2{1.0, 0.0}, Vec2{0.0, 1.0}, 0.0);
    auto aug_prob = make_aug_problem(prob);
    VelocityVerletStepper<decltype(aug_prob)> stepper;

    Vec2 r{1.0, 0.0}, v{0.0, 1.0};
    double t = 0.0, dt = 0.001;
    const double initial_energy = kepler_energy(r, v);
    const double initial_angular_momentum = r.x * v.y - r.y * v.x;
    double max_energy_drift = 0.0;
    double max_angular_drift = 0.0;
    double min_radius = 1.0, max_radius = 1.0;

    for (int i = 0; i < 200000; ++i) {
        auto result = stepper.step(aug_prob, t, {r, v}, dt);
        t += dt;
        r = result.y.y;
        v = result.y.yp;
        const double energy = kepler_energy(r, v);
        const double angular_momentum = r.x * v.y - r.y * v.x;
        const double radius = std::hypot(r.x, r.y);
        max_energy_drift = std::max(max_energy_drift, std::abs(energy - initial_energy));
        max_angular_drift = std::max(max_angular_drift,
                                     std::abs(angular_momentum - initial_angular_momentum));
        min_radius = std::min(min_radius, radius);
        max_radius = std::max(max_radius, radius);
    }

    CHECK(max_energy_drift < 1e-9);
    CHECK(max_angular_drift < 1e-10);
    CHECK(min_radius >= 1.0 - 2e-6);
    CHECK(max_radius <= 1.0 + 2e-6);
}

TEST_CASE("Verlet - quartic oscillator energy remains bounded", "[verlet][energy][nonlinear]")
{
    auto prob = make_separable([](const double& x) { return -x * x * x; }, 1.0, 0.0, 0.0);
    auto aug_prob = make_aug_problem(prob);
    VelocityVerletStepper<decltype(aug_prob)> stepper;

    double t = 0.0, x = 1.0, v = 0.0, dt = 0.001;
    const double initial_energy = 0.5 * v * v + 0.25 * std::pow(x, 4);
    double max_energy_drift = 0.0;

    for (int i = 0; i < 100000; ++i) {
        auto result = stepper.step(aug_prob, t, {x, v}, dt);
        t += dt;
        x = result.y.y;
        v = result.y.yp;
        const double energy = 0.5 * v * v + 0.25 * std::pow(x, 4);
        max_energy_drift = std::max(max_energy_drift, std::abs(energy - initial_energy));
    }

    CHECK(max_energy_drift < 1e-6);
}

TEST_CASE("Verlet - time reversal restores the initial state", "[verlet][backward][regression]")
{
    auto forward_problem = make_separable([](const double& x) { return -x; },
                                           1.0, 0.0, 2.0);
    Options forward_options;
    forward_options.t_end = 12.0;
    forward_options.dt = 0.01;
    auto forward = solve_ivp(forward_problem, Verlet{}, forward_options);
    REQUIRE(forward.success);

    auto backward_problem = make_separable([](const double& x) { return -x; },
                                            forward.y.back(), forward.yp.back(),
                                            forward_options.t_end);
    Options backward_options;
    backward_options.t_end = 2.0;
    backward_options.dt = -0.01;
    auto backward = solve_ivp(backward_problem, Verlet{}, backward_options);
    REQUIRE(backward.success);

    CHECK_THAT(backward.y.back(), WithinAbs(1.0, 1e-10));
    CHECK_THAT(backward.yp.back(), WithinAbs(0.0, 1e-10));
}

TEST_CASE("Verlet - nonfinite acceleration is rejected", "[verlet][validation]")
{
    auto prob = make_separable([](const double&) {
        return std::numeric_limits<double>::quiet_NaN();
    }, 1.0, 0.0, 0.0);
    Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;

    auto sol = solve_ivp(prob, Verlet{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.message == "Non-finite state");
    REQUIRE(sol.t.size() == 1);
    CHECK(sol.t.front() == 0.0);
}
