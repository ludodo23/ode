#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <cmath>
#include <limits>

#include "test_problems.hpp"
#include "ode.hpp"

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include <Eigen/Dense>
#endif

using namespace ode;
using namespace ode::test;
using Catch::Matchers::WithinAbs;

TEST_CASE("Yoshida - optimized composition matches three Verlet steps", "[yoshida][composition]")
{
    int evaluations = 0;
    auto problem = make_separable([&](const double& x) {
        ++evaluations;
        return -x;
    }, 1.0, 0.0, 0.0);
    auto augmented = make_aug_problem(problem);
    YoshidaStepper<decltype(augmented)> yoshida;
    VelocityVerletStepper<decltype(augmented)> verlet;

    const double cbrt2 = std::cbrt(2.0);
    const double w1 = 1.0 / (2.0 - cbrt2);
    const double w0 = -cbrt2 / (2.0 - cbrt2);
    const double h = 0.2;
    CHECK_THAT(w0 + 2.0 * w1, WithinAbs(1.0, 1e-15));
    CHECK_THAT(w0 * w0 * w0 + 2.0 * w1 * w1 * w1, WithinAbs(0.0, 1e-15));

    AugmentedState<double> initial{1.0, 0.0};
    auto first = verlet.step(augmented, 0.0, initial, w1 * h);
    auto second = verlet.step(augmented, w1 * h, first.y, w0 * h);
    auto expected = verlet.step(augmented, (w1 + w0) * h, second.y, w1 * h);

    evaluations = 0;
    auto actual = yoshida.step(augmented, 0.0, initial, h);
    CHECK(evaluations == 4);
    CHECK_THAT(actual.y.y, WithinAbs(expected.y.y, 1e-14));
    CHECK_THAT(actual.y.yp, WithinAbs(expected.y.yp, 1e-14));
}

TEST_CASE("Yoshida - fourth-order convergence on harmonic oscillator", "[yoshida][convergence]")
{
    auto problem = make_separable([](const double& x) { return -x; }, 1.0, 0.0, 0.0);

    Options coarse_options;
    coarse_options.t_end = 1.0;
    coarse_options.dt = 0.1;
    auto coarse = solve_ivp(problem, Yoshida{}, coarse_options);

    Options fine_options = coarse_options;
    fine_options.dt = 0.05;
    auto fine = solve_ivp(problem, Yoshida{}, fine_options);

    REQUIRE(coarse.success);
    REQUIRE(fine.success);
    const double coarse_error = std::abs(coarse.y.back() - std::cos(1.0));
    const double fine_error = std::abs(fine.y.back() - std::cos(1.0));
    const double order = std::log(coarse_error / fine_error) / std::log(2.0);
    CHECK(order > 3.8);
    CHECK(order < 4.2);
}

TEST_CASE("Yoshida - harmonic energy remains bounded", "[yoshida][energy]")
{
    auto problem = make_separable([](const double& x) { return -x; }, 1.0, 0.0, 0.0);
    auto augmented = make_aug_problem(problem);
    YoshidaStepper<decltype(augmented)> stepper;

    double t = 0.0;
    double x = 1.0;
    double v = 0.0;
    const double dt = 0.01;
    const double initial_energy = 0.5;
    double max_energy_drift = 0.0;

    for (int i = 0; i < 10000; ++i) {
        auto result = stepper.step(augmented, t, {x, v}, dt);
        t += dt;
        x = result.y.y;
        v = result.y.yp;
        const double energy = 0.5 * (x * x + v * v);
        max_energy_drift = std::max(max_energy_drift, std::abs(energy - initial_energy));
    }

    CHECK(max_energy_drift < 1e-8);
}

TEST_CASE("Yoshida - Kepler invariants remain bounded", "[yoshida][kepler][invariant]")
{
    auto problem = make_separable(KeplerAccel{}, Vec2{1.0, 0.0}, Vec2{0.0, 1.0}, 0.0);
    auto augmented = make_aug_problem(problem);
    YoshidaStepper<decltype(augmented)> stepper;

    Vec2 r{1.0, 0.0};
    Vec2 v{0.0, 1.0};
    double t = 0.0;
    const double dt = 0.001;
    const double initial_energy = kepler_energy(r, v);
    const double initial_angular_momentum = r.x * v.y - r.y * v.x;
    double max_energy_drift = 0.0;
    double max_angular_drift = 0.0;
    double min_radius = 1.0;
    double max_radius = 1.0;

    for (int i = 0; i < 20000; ++i) {
        auto result = stepper.step(augmented, t, {r, v}, dt);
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
    CHECK(max_angular_drift < 1e-9);
    CHECK(min_radius > 1.0 - 1e-6);
    CHECK(max_radius < 1.0 + 1e-6);
}

TEST_CASE("Yoshida - time reversal restores the initial state", "[yoshida][backward]")
{
    auto forward_problem = make_separable([](const double& x) { return -x; },
                                           1.0, 0.0, 0.0);
    Options forward_options;
    forward_options.t_end = 2.0;
    forward_options.dt = 0.05;
    auto forward = solve_ivp(forward_problem, Yoshida{}, forward_options);
    REQUIRE(forward.success);

    auto backward_problem = make_separable([](const double& x) { return -x; },
                                            forward.y.back(), forward.yp.back(), 2.0);
    Options backward_options;
    backward_options.t_end = 0.0;
    backward_options.dt = -0.05;
    auto backward = solve_ivp(backward_problem, Yoshida{}, backward_options);
    REQUIRE(backward.success);

    CHECK_THAT(backward.y.back(), WithinAbs(1.0, 1e-10));
    CHECK_THAT(backward.yp.back(), WithinAbs(0.0, 1e-10));
}

TEST_CASE("Yoshida - rejects incompatible problems and nonfinite acceleration", "[yoshida][validation]")
{
    Options options;
    options.t_end = 1.0;
    options.dt = 0.1;

    SECTION("first-order problem")
    {
        auto problem = make_problem([](double, double y) { return -y; }, 0.0, 1.0);
        auto solution = solve_ivp(problem, Yoshida{}, options);
        CHECK_FALSE(solution.success);
        CHECK(solution.message == "Symplectic steppers require a separable problem");
        CHECK(solution.y.empty());
    }

    SECTION("general second-order problem")
    {
        auto problem = make_second_order_problem(
            [](double, const double& y, const double& v) { return -y - v; },
            0.0, 1.0, 0.0);
        auto solution = solve_ivp(problem, Yoshida{}, options);
        CHECK_FALSE(solution.success);
        CHECK(solution.message == "Symplectic steppers require a separable problem");
        CHECK(solution.y.empty());
    }

    SECTION("nonfinite acceleration")
    {
        auto problem = make_separable([](const double&) {
            return std::numeric_limits<double>::quiet_NaN();
        }, 1.0, 0.0, 0.0);
        auto solution = solve_ivp(problem, Yoshida{}, options);
        CHECK_FALSE(solution.success);
        CHECK(solution.message == "Non-finite state");
        REQUIRE(solution.t.size() == 1);
        CHECK(solution.t.front() == 0.0);
    }
}

TEST_CASE("Yoshida - session checkpoints preserve fixed-step replay", "[yoshida][session]")
{
    auto problem = make_separable([](const double& x) { return -x; }, 1.0, 0.0, 0.0);
    Options options;
    options.dt = 0.05;

    auto session = make_integrator(problem, Yoshida{}, options);
    REQUIRE(session.advance_to(0.3));
    auto saved = session.checkpoint();

    REQUIRE(session.advance_to(0.7));
    const double expected = session.state().y;
    session.restore(saved);
    REQUIRE(session.advance_to(0.7));
    CHECK(session.time() == 0.7);
    CHECK_THAT(session.state().y, WithinAbs(expected, 1e-14));
}

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
TEST_CASE("Yoshida - Eigen vector state", "[yoshida][eigen]")
{
    using Vec = Eigen::VectorXd;
    Vec initial_position = Vec::Ones(2);
    Vec initial_velocity = Vec::Zero(2);
    auto problem = make_separable([](const Vec& x) -> Vec { return -x; },
                                  initial_position, initial_velocity, 0.0);
    Options options;
    options.t_end = 1.0;
    options.dt = 0.05;

    auto solution = solve_ivp(problem, Yoshida{}, options);
    REQUIRE(solution.success);
    CHECK_THAT(solution.y.back()[0], WithinAbs(std::cos(1.0), 1e-5));
    CHECK_THAT(solution.y.back()[1], WithinAbs(std::cos(1.0), 1e-5));
    CHECK_THAT(solution.yp.back()[0], WithinAbs(-std::sin(1.0), 1e-5));
    CHECK_THAT(solution.yp.back()[1], WithinAbs(-std::sin(1.0), 1e-5));
}
#endif
