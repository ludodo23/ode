#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <limits>

#include "ode.hpp"

namespace {

void check_invalid_options(ode::Options opts, const char* message)
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    auto sol = ode::solve_ivp(prob, ode::RK45{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.message == message);
    CHECK(sol.n_steps == 0);
    CHECK(sol.y.empty());
}

void check_invalid_epochs(double t0, double t_end)
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, t0, 1.0);

    ode::Options opts;
    opts.t_end = t_end;

    auto sol = ode::solve_ivp(prob, ode::RK45{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.message == "Invalid integration epochs");
    CHECK(sol.n_steps == 0);
    CHECK(sol.y.empty());
}

template<typename Method>
void check_nonfinite_initial_state(double value)
{
    auto prob = ode::make_problem([](double, double) { return 0.0; }, 0.0, value);

    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;

    auto sol = ode::solve_ivp(prob, Method{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.message == "Non-finite initial state");
    CHECK(sol.n_steps == 0);
    CHECK(sol.y.size() == 1);
}

} // namespace

TEST_CASE("Options - invalid tolerances are rejected", "[options][regression]")
{
    SECTION("negative rtol")
    {
        ode::Options opts;
        opts.rtol = -1e-6;
        check_invalid_options(opts, "Invalid tolerances");
    }

    SECTION("negative atol")
    {
        ode::Options opts;
        opts.atol = -1e-9;
        check_invalid_options(opts, "Invalid tolerances");
    }

    SECTION("NaN rtol")
    {
        ode::Options opts;
        opts.rtol = std::numeric_limits<double>::quiet_NaN();
        check_invalid_options(opts, "Invalid tolerances");
    }

    SECTION("infinite atol")
    {
        ode::Options opts;
        opts.atol = std::numeric_limits<double>::infinity();
        check_invalid_options(opts, "Invalid tolerances");
    }
}

TEST_CASE("Options - invalid steps are rejected", "[options][regression]")
{
    SECTION("zero dt")
    {
        ode::Options opts;
        opts.dt = 0.0;
        check_invalid_options(opts, "Invalid time step");
    }

    SECTION("negative dt")
    {
        ode::Options opts;
        opts.dt = -1.0;
        check_invalid_options(opts, "Invalid time step");
    }

    SECTION("NaN dt")
    {
        ode::Options opts;
        opts.dt = std::numeric_limits<double>::quiet_NaN();
        check_invalid_options(opts, "Invalid time step");
    }

    SECTION("negative dt_min")
    {
        ode::Options opts;
        opts.dt_min = -1.0;
        check_invalid_options(opts, "Invalid step bounds");
    }

    SECTION("zero dt_max")
    {
        ode::Options opts;
        opts.dt_max = 0.0;
        check_invalid_options(opts, "Invalid step bounds");
    }

    SECTION("dt_max below dt_min")
    {
        ode::Options opts;
        opts.dt_min = 0.1;
        opts.dt_max = 0.01;
        check_invalid_options(opts, "Invalid step bounds");
    }
}

TEST_CASE("Options - invalid epochs are rejected", "[options][regression]")
{
    SECTION("NaN initial time")
    {
        check_invalid_epochs(std::numeric_limits<double>::quiet_NaN(), 1.0);
    }

    SECTION("infinite final time")
    {
        check_invalid_epochs(0.0, std::numeric_limits<double>::infinity());
    }

    SECTION("infinite initial and final time")
    {
        check_invalid_epochs(std::numeric_limits<double>::infinity(),
                             std::numeric_limits<double>::infinity());
    }
}

TEST_CASE("Options - nonfinite initial state is rejected", "[options][regression]")
{
    SECTION("fixed stepper")
    {
        check_nonfinite_initial_state<ode::RK4>(std::numeric_limits<double>::quiet_NaN());
    }

    SECTION("adaptive stepper")
    {
        check_nonfinite_initial_state<ode::RK45>(std::numeric_limits<double>::infinity());
    }
}

TEST_CASE("Options - nonfinite fixed-step result is rejected", "[options][regression]")
{
    auto prob = ode::make_problem(
        [](double, double) { return std::numeric_limits<double>::quiet_NaN(); }, 0.0, 1.0);

    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;

    auto sol = ode::solve_ivp(prob, ode::RK4{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.message == "Non-finite state");
    CHECK(sol.n_steps == 0);
    CHECK(sol.y.size() == 1);
}
