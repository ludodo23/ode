#include <catch2/catch_test_macros.hpp>

#include "ode.hpp"

TEST_CASE("Integration - reports incomplete integration", "[integration][regression]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);

    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;
    opts.max_steps = 2;

    auto sol = ode::solve_ivp(prob, ode::RK4{}, opts);

    REQUIRE(sol.t.size() > 0);
    CHECK_FALSE(sol.success);
    CHECK(sol.t.back() < opts.t_end);
    CHECK(sol.message == "Max step attempts reached");
}

TEST_CASE("Integration - detects time step underflow", "[integration][regression]")
{
    const double t0 = 1e16;
    auto prob = ode::make_problem([](double, double y) { return -y; }, t0, 1.0);

    ode::Options opts;
    opts.t_end = t0 + 2.0;
    opts.dt = 1.0;

    auto sol = ode::solve_ivp(prob, ode::RK4{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.n_steps == 0);
    CHECK(sol.message == "Step underflow or invalid step");
}
