#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <limits>

#include "ode.hpp"
#include "test_problems.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Variational - scalar sensitivity matches analysis and finite differences", "[variational][scalar]")
{
    auto problem = ode::make_variational_problem(
        [](double, double y, double p) { return p * y; }, 0.0, 1.0, 2.0, 0.0);
    ode::Options options;
    options.dt = 0.001;
    options.t_end = 1.0;

    auto solution = ode::solve_ivp(problem, ode::RK4{}, options);
    REQUIRE(solution.success);
    CHECK_THAT(solution.y.back(), WithinAbs(std::exp(2.0), 1e-5));
    CHECK_THAT(solution.yp.back(), WithinAbs(std::exp(2.0), 1e-4));

    const double h = 1e-4;
    auto plus_problem = ode::make_problem(
        [p = 2.0 + h](double, double y) { return p * y; }, 0.0, 1.0);
    auto minus_problem = ode::make_problem(
        [p = 2.0 - h](double, double y) { return p * y; }, 0.0, 1.0);
    auto plus = ode::solve_ivp(plus_problem, ode::RK4{}, options);
    auto minus = ode::solve_ivp(minus_problem, ode::RK4{}, options);
    REQUIRE(plus.success);
    REQUIRE(minus.success);
    const double finite_difference = (plus.y.back() - minus.y.back()) / (2.0 * h);
    CHECK_THAT(solution.yp.back(), WithinAbs(finite_difference, 1e-4));
}

TEST_CASE("Variational - vector state sensitivity matches analysis", "[variational][vector]")
{
    using State = ode::test::State2D;
    const double p = 1.3;
    const double t_end = 0.5;
    auto problem = ode::make_variational_problem(
        [](double, const State& y, double parameter) {
            return State{parameter * y.v, -parameter * y.x};
        },
        0.0, State{1.0, 0.0}, p, State{0.0, 0.0});
    ode::Options options;
    options.dt = 0.001;
    options.t_end = t_end;

    auto solution = ode::solve_ivp(problem, ode::RK4{}, options);
    REQUIRE(solution.success);

    CHECK_THAT(solution.y.back().x, WithinAbs(std::cos(p * t_end), 1e-4));
    CHECK_THAT(solution.y.back().v, WithinAbs(-std::sin(p * t_end), 1e-4));
    CHECK_THAT(solution.yp.back().x, WithinAbs(-t_end * std::sin(p * t_end), 2e-4));
    CHECK_THAT(solution.yp.back().v, WithinAbs(-t_end * std::cos(p * t_end), 2e-4));
}

TEST_CASE("Variational - backward sensitivity integration", "[variational][backward]")
{
    const double p = 2.0;
    auto problem = ode::make_variational_problem(
        [](double, double y, double parameter) { return parameter * y; },
        1.0, std::exp(p), p, std::exp(p));
    ode::Options options;
    options.dt = -0.001;
    options.t_end = 0.0;

    auto solution = ode::solve_ivp(problem, ode::RK4{}, options);
    REQUIRE(solution.success);
    CHECK_THAT(solution.y.back(), WithinAbs(1.0, 1e-5));
    CHECK_THAT(solution.yp.back(), WithinAbs(0.0, 1e-4));
}

TEST_CASE("Variational - adaptive integration preserves sensitivity", "[variational][adaptive]")
{
    auto problem = ode::make_variational_problem(
        [](double, double y, double p) { return p * y; }, 0.0, 1.0, 2.0, 0.0);
    ode::Options options;
    options.dt = 0.05;
    options.t_end = 1.0;
    options.rtol = 1e-8;
    options.atol = 1e-10;

    auto solution = ode::solve_ivp(problem, ode::RK45{}, options);
    REQUIRE(solution.success);
    CHECK_THAT(solution.y.back(), WithinAbs(std::exp(2.0), 1e-5));
    CHECK_THAT(solution.yp.back(), WithinAbs(std::exp(2.0), 1e-4));
}

TEST_CASE("Variational - nonfinite parameter fails explicitly", "[variational][validation]")
{
    auto problem = ode::make_variational_problem(
        [](double, double y, double p) { return p * y; }, 0.0, 1.0,
        std::numeric_limits<double>::quiet_NaN(), 0.0);
    ode::Options options;
    options.dt = 0.1;
    options.t_end = 1.0;

    auto solution = ode::solve_ivp(problem, ode::RK4{}, options);

    CHECK_FALSE(solution.success);
    CHECK(solution.message == "Non-finite state");
}
