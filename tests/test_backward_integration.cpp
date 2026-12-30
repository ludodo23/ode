#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>

#include "ode.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Backward - fixed step restores the initial state", "[backward][fixed]")
{
    auto rhs = [](double, double y) { return -y; };
    auto forward_problem = ode::make_problem(rhs, 0.0, 1.0);

    ode::Options forward_opts;
    forward_opts.t_end = 1.0;
    forward_opts.dt = 0.01;
    auto forward_sol = ode::solve_ivp(forward_problem, ode::RK4{}, forward_opts);
    REQUIRE(forward_sol.success);

    auto backward_problem = ode::make_problem(rhs, 1.0, forward_sol.y.back());
    ode::Options backward_opts;
    backward_opts.t_end = 0.0;
    backward_opts.dt = -0.01;
    auto backward_sol = ode::solve_ivp(backward_problem, ode::RK4{}, backward_opts);

    REQUIRE(backward_sol.success);
    CHECK(backward_sol.n_steps == 100);
    CHECK(backward_sol.t.front() == 1.0);
    CHECK(backward_sol.t.back() == 0.0);
    CHECK_THAT(backward_sol.y.back(), WithinAbs(1.0, 1e-7));
    for (std::size_t i = 1; i < backward_sol.t.size(); ++i)
        CHECK(backward_sol.t[i] < backward_sol.t[i - 1]);
}

TEST_CASE("Backward - adaptive dense output follows descending epochs", "[backward][adaptive][dense]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; },
                                  1.0, std::exp(-1.0));
    ode::Options opts;
    opts.t_end = 0.0;
    opts.dt = -0.2;
    opts.rtol = 1e-10;
    opts.atol = 1e-12;
    opts.t_eval = {1.0, 0.75, 0.5, 0.25, 0.0};

    auto sol = ode::solve_ivp(prob, ode::RK23Dense{}, opts);

    REQUIRE(sol.success);
    REQUIRE(sol.t == opts.t_eval);
    REQUIRE(sol.y.size() == opts.t_eval.size());
    for (std::size_t i = 0; i < sol.y.size(); ++i)
        CHECK_THAT(sol.y[i], WithinAbs(std::exp(-sol.t[i]), 1e-6));
}

TEST_CASE("Backward - a single descending sampling epoch is complete", "[backward][dense]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; },
                                  1.0, std::exp(-1.0));
    ode::Options opts;
    opts.t_end = 0.0;
    opts.dt = -0.1;
    opts.rtol = 1e-10;
    opts.atol = 1e-12;
    opts.t_eval = {0.5};

    auto sol = ode::solve_ivp(prob, ode::RK23Dense{}, opts);

    REQUIRE(sol.success);
    REQUIRE(sol.t.size() == 1);
    CHECK(sol.t.front() == 0.5);
    CHECK_THAT(sol.y.front(), WithinAbs(std::exp(-0.5), 1e-6));
}

TEST_CASE("Backward - invalid directions and epochs are rejected", "[backward][validation]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; },
                                  1.0, std::exp(-1.0));

    SECTION("positive step for a backward interval")
    {
        ode::Options opts;
        opts.t_end = 0.0;
        opts.dt = 0.1;
        auto sol = ode::solve_ivp(prob, ode::RK4{}, opts);

        CHECK_FALSE(sol.success);
        CHECK(sol.message == "Invalid time step");
        CHECK(sol.y.empty());
    }

    SECTION("ascending sampling epochs")
    {
        ode::Options opts;
        opts.t_end = 0.0;
        opts.dt = -0.1;
        opts.t_eval = {0.0, 0.5, 1.0};
        auto sol = ode::solve_ivp(prob, ode::RK23Dense{}, opts);

        CHECK_FALSE(sol.success);
        CHECK(sol.message == "Sampling epochs not sorted");
        CHECK(sol.y.empty());
    }

    SECTION("epoch outside the backward interval")
    {
        ode::Options opts;
        opts.t_end = 0.0;
        opts.dt = -0.1;
        opts.t_eval = {1.0, 0.5, -0.1};
        auto sol = ode::solve_ivp(prob, ode::RK23Dense{}, opts);

        CHECK_FALSE(sol.success);
        CHECK(sol.message == "Sampling epochs out of bounds");
        CHECK(sol.y.empty());
    }
}

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
TEST_CASE("Backward - BDF integrates a reversible system", "[backward][stiff]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; },
                                  1.0, std::exp(-1.0));
    ode::Options opts;
    opts.t_end = 0.0;
    opts.dt = -0.05;
    opts.rtol = 1e-8;
    opts.atol = 1e-10;

    auto sol = ode::solve_ivp(prob, ode::BDF{}, opts);

    REQUIRE(sol.success);
    CHECK(sol.t.back() == 0.0);
    CHECK_THAT(sol.y.back(), WithinAbs(1.0, 1e-5));
}

TEST_CASE("Backward - Radau IIA integrates a reversible system", "[backward][stiff]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; },
                                  1.0, std::exp(-1.0));
    ode::Options opts;
    opts.t_end = 0.0;
    opts.dt = -0.05;
    opts.rtol = 1e-8;
    opts.atol = 1e-10;

    auto sol = ode::solve_ivp(prob, ode::RadauIIA{}, opts);

    REQUIRE(sol.success);
    CHECK(sol.t.back() == 0.0);
    CHECK_THAT(sol.y.back(), WithinAbs(1.0, 1e-6));
}
#endif
