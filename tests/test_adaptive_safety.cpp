#include <catch2/catch_test_macros.hpp>

#include "ode.hpp"

TEST_CASE("Adaptive - impossible tolerances are bounded", "[adaptive][regression]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);

    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 1e-2;
    opts.dt_min = 0.0;
    opts.rtol = 0.0;
    opts.atol = 0.0;
    opts.max_steps = 5;

    auto sol = ode::solve_ivp(prob, ode::RK45{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.n_steps == 0);
    CHECK(sol.n_rejected > 0);
    CHECK(sol.n_steps + sol.n_rejected <= opts.max_steps);
    CHECK_FALSE(sol.message.empty());
}

TEST_CASE("Adaptive - rejected minimum step fails explicitly", "[adaptive][regression]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);

    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 1e-2;
    opts.dt_min = opts.dt;
    opts.rtol = 0.0;
    opts.atol = 0.0;
    opts.max_steps = 100;

    auto sol = ode::solve_ivp(prob, ode::RK45{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.n_steps == 0);
    CHECK(sol.n_rejected == 1);
    CHECK(sol.message == "Rejected step cannot be reduced");
}
