#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <cstddef>
#include <limits>

#include "ode.hpp"

namespace {

void check_nonfinite_rhs(double value)
{
    auto prob = ode::make_problem([value](double, double) { return value; }, 0.0, 1.0);

    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.01;
    opts.max_steps = 20;

    auto sol = ode::solve_ivp(prob, ode::RK45{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.n_steps == 0);
    CHECK(sol.n_rejected > 0);
    CHECK(sol.y.size() == 1);
    CHECK_FALSE(sol.message.empty());
}

} // namespace

TEST_CASE("Adaptive - rejected steps are excluded from solution", "[adaptive][regression]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);

    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.5;
    opts.rtol = 1e-12;
    opts.atol = 1e-14;
    opts.max_steps = 1000;

    auto sol = ode::solve_ivp(prob, ode::RK45{}, opts);

    REQUIRE(sol.success);
    CHECK(sol.n_rejected > 0);
    CHECK(sol.n_steps > 0);
    CHECK(sol.t.size() == static_cast<std::size_t>(sol.n_steps + 1));
    CHECK(sol.y.size() == sol.t.size());
    CHECK(sol.t.back() == opts.t_end);
    CHECK(std::abs(sol.y.back() - std::exp(-1.0)) < 1e-8);
}

TEST_CASE("Adaptive - dense output remains accurate after rejected steps", "[adaptive][dense][regression]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);

    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.5;
    opts.rtol = 1e-12;
    opts.atol = 1e-14;
    opts.max_steps = 1000;
    opts.t_eval = {0.0, 0.1, 0.5, 0.9, 1.0};

    auto sol = ode::solve_ivp(prob, ode::RK45Dense{}, opts);

    REQUIRE(sol.success);
    CHECK(sol.n_rejected > 0);
    REQUIRE(sol.t.size() == opts.t_eval.size());

    for (std::size_t i = 0; i < sol.t.size(); ++i) {
        CHECK(sol.t[i] == opts.t_eval[i]);
        CHECK(std::abs(sol.y[i] - std::exp(-sol.t[i])) < 1e-3);
    }
}

TEST_CASE("Adaptive - nonfinite RHS fails explicitly", "[adaptive][regression]")
{
    SECTION("NaN")
    {
        check_nonfinite_rhs(std::numeric_limits<double>::quiet_NaN());
    }

    SECTION("Infinity")
    {
        check_nonfinite_rhs(std::numeric_limits<double>::infinity());
    }
}
