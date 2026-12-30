#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <limits>
#include <vector>

#include "ode.hpp"

using Catch::Matchers::WithinAbs;

TEST_CASE("Events - nonterminal roots and direction", "[events][regression]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;

    SECTION("recorded in solution")
    {
        std::vector<ode::Event<double>> events;
        events.emplace_back([](double t, const double&) { return t - 0.5; });
        auto sol = ode::solve_ivp(prob, ode::RK4{}, opts, events);

        REQUIRE(sol.success);
        REQUIRE(sol.t_events.size() == 1);
        CHECK_THAT(sol.t_events.front(), WithinAbs(0.5, 1e-9));
        REQUIRE(sol.event_indices.size() == 1);
        CHECK(sol.event_indices.front() == 0);
        REQUIRE(sol.terminal_events.size() == 1);
        CHECK_FALSE(sol.terminal_events.front());
        CHECK(sol.t.back() == 1.0);
    }

    SECTION("direction filtered")
    {
        std::vector<ode::Event<double>> events;
        events.emplace_back([](double t, const double&) { return t - 0.5; }, -1);
        auto sol = ode::solve_ivp(prob, ode::RK4{}, opts, events);

        REQUIRE(sol.success);
        CHECK(sol.t_events.empty());
        CHECK(sol.t.back() == 1.0);
    }
}

TEST_CASE("Events - terminal root truncates integration", "[events][terminal]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;
    std::vector<ode::Event<double>> events;
    events.emplace_back([](double t, const double&) { return t - 0.45; }, 0, true);

    auto sol = ode::solve_ivp(prob, ode::RK4{}, opts, events);

    REQUIRE(sol.success);
    CHECK(sol.message == "Terminal event");
    CHECK(sol.n_steps == 5);
    CHECK_THAT(sol.t.back(), WithinAbs(0.45, 1e-9));
    CHECK_THAT(sol.y.back(), WithinAbs(std::exp(-0.45), 1e-3));
    REQUIRE(sol.t_events.size() == 1);
    CHECK_THAT(sol.t_events.front(), WithinAbs(0.45, 1e-9));
    REQUIRE(sol.terminal_events.size() == 1);
    CHECK(sol.terminal_events.front());
}

TEST_CASE("Events - simultaneous roots are preserved", "[events][terminal]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;
    std::vector<ode::Event<double>> events;
    events.emplace_back([](double t, const double&) { return t - 0.5; }, 0, true);
    events.emplace_back([](double t, const double&) { return t - 0.5; });
    events.emplace_back([](double t, const double&) { return t - 0.5; });

    auto sol = ode::solve_ivp(prob, ode::RK4{}, opts, events);

    REQUIRE(sol.success);
    REQUIRE(sol.t_events.size() == 3);
    REQUIRE(sol.event_indices.size() == 3);
    CHECK(sol.event_indices[0] == 0);
    CHECK(sol.event_indices[1] == 1);
    CHECK(sol.event_indices[2] == 2);
    REQUIRE(sol.terminal_events.size() == 3);
    CHECK(sol.terminal_events[0]);
    CHECK_FALSE(sol.terminal_events[1]);
    CHECK_FALSE(sol.terminal_events[2]);
    for (double t : sol.t_events) CHECK_THAT(t, WithinAbs(0.5, 1e-9));
    CHECK_THAT(sol.t.back(), WithinAbs(0.5, 1e-9));
}

TEST_CASE("Events - adaptive dense root uses continuous state", "[events][dense]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.2;
    opts.rtol = 1e-10;
    opts.atol = 1e-12;
    std::vector<ode::Event<double>> events;
    events.emplace_back([](double, const double& y) { return y - 0.5; }, 0, true);

    auto sol = ode::solve_ivp(prob, ode::RK23Dense{}, opts, events);

    REQUIRE(sol.success);
    REQUIRE(sol.t_events.size() == 1);
    CHECK_THAT(sol.t_events.front(), WithinAbs(std::log(2.0), 1e-5));
    REQUIRE(sol.y_events.size() == 1);
    CHECK_THAT(sol.y_events.front(), WithinAbs(0.5, 1e-6));
    CHECK(sol.n_steps > 0);
}

TEST_CASE("Events - augmented state reaches event callback", "[events][second-order]")
{
    using Aug = ode::AugmentedState<double>;
    auto prob = ode::make_separable([](const double& x) { return -x; },
                                    1.0, 0.0, 0.0);
    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.01;
    std::vector<ode::Event<Aug>> events;
    events.emplace_back([](double, const Aug& z) { return z.y - 0.6; }, 0, true);

    auto sol = ode::solve_ivp(prob, ode::Verlet{}, opts, events);

    REQUIRE(sol.success);
    const double expected = std::acos(0.6);
    REQUIRE(sol.t_events.size() == 1);
    CHECK_THAT(sol.t_events.front(), WithinAbs(expected, 1e-4));
    REQUIRE(sol.y_events.size() == 1);
    CHECK_THAT(sol.y_events.front(), WithinAbs(0.6, 1e-5));
    REQUIRE(sol.yp_events.size() == 1);
    CHECK_THAT(sol.yp_events.front(), WithinAbs(-std::sin(expected), 1e-4));
}

TEST_CASE("Events - backward integration respects direction", "[events][backward]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; },
                                  1.0, std::exp(-1.0));
    ode::Options opts;
    opts.t_end = 0.0;
    opts.dt = -0.1;

    SECTION("matching direction")
    {
        std::vector<ode::Event<double>> events;
        events.emplace_back([](double t, const double&) { return t - 0.5; }, -1);
        auto sol = ode::solve_ivp(prob, ode::RK4{}, opts, events);

        REQUIRE(sol.success);
        REQUIRE(sol.t_events.size() == 1);
        CHECK_THAT(sol.t_events.front(), WithinAbs(0.5, 1e-9));
    }

    SECTION("opposite direction")
    {
        std::vector<ode::Event<double>> events;
        events.emplace_back([](double t, const double&) { return t - 0.5; }, 1);
        auto sol = ode::solve_ivp(prob, ode::RK4{}, opts, events);

        REQUIRE(sol.success);
        CHECK(sol.t_events.empty());
        CHECK(sol.t.back() == 0.0);
    }
}

TEST_CASE("Events - initial terminal and nonfinite values", "[events][validation]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;

    SECTION("initial terminal event")
    {
        std::vector<ode::Event<double>> events;
        events.emplace_back([](double, const double&) { return 0.0; }, 0, true);
        auto sol = ode::solve_ivp(prob, ode::RK4{}, opts, events);

        REQUIRE(sol.success);
        CHECK(sol.message == "Terminal event");
        CHECK(sol.n_steps == 0);
        REQUIRE(sol.t_events.size() == 1);
        CHECK(sol.t_events.front() == 0.0);
        REQUIRE(sol.terminal_events.size() == 1);
        CHECK(sol.terminal_events.front());
    }

    SECTION("nonfinite event value")
    {
        std::vector<ode::Event<double>> events;
        events.emplace_back([](double, const double&) {
            return std::numeric_limits<double>::quiet_NaN();
        });
        auto sol = ode::solve_ivp(prob, ode::RK4{}, opts, events);

        CHECK_FALSE(sol.success);
        CHECK(sol.message == "Non-finite event");
        CHECK(sol.n_steps == 0);
    }
}
