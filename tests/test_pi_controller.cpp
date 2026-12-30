#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>
#include <limits>

#include "ode.hpp"

using Catch::Matchers::WithinAbs;

namespace {

void check_invalid_pi_options(ode::Options options)
{
    auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    auto solution = ode::solve_ivp(problem, ode::RK45{}, options);

    CHECK_FALSE(solution.success);
    CHECK(solution.message == "Invalid PI controller gains");
    CHECK(solution.n_steps == 0);
}

}

TEST_CASE("PI controller - zero integral gain preserves I controller", "[controller][pi]")
{
    ode::AdaptiveController reference{0.1, 1e-6, 1e-9, 1e-12, 10.0, 3};
    ode::AdaptiveController controller{0.1, 1e-6, 1e-9, 1e-12, 10.0, 3, 1.0, 0.0};

    for (double error : {0.25, 2.0, 0.5, 0.1}) {
        reference.set_attempted_dt(reference.dt());
        controller.set_attempted_dt(controller.dt());
        CHECK(reference.accept_normalized(error) == controller.accept_normalized(error));
        CHECK_THAT(controller.dt(), WithinAbs(reference.dt(), 1e-15));
    }

    CHECK(controller.kp() == 1.0);
    CHECK(controller.ki() == 0.0);
}

TEST_CASE("PI controller - integral term uses the last accepted error", "[controller][pi]")
{
    ode::AdaptiveController controller{1.0, 1e-6, 1e-9, 0.0, 100.0, 1, 1.0, 1.0};

    controller.set_attempted_dt(1.0);
    REQUIRE(controller.accept_normalized(0.25));
    CHECK_THAT(controller.dt(), WithinAbs(3.6, 1e-12));

    controller.set_attempted_dt(controller.dt());
    REQUIRE(controller.accept_normalized(0.5));
    CHECK_THAT(controller.dt(), WithinAbs(1.62, 1e-12));

    controller.set_attempted_dt(controller.dt());
    CHECK_FALSE(controller.accept_normalized(2.0));
    CHECK_THAT(controller.dt(), WithinAbs(0.3645, 1e-12));

    controller.set_attempted_dt(controller.dt());
    REQUIRE(controller.accept_normalized(0.4));
    CHECK_THAT(controller.dt(), WithinAbs(0.4100625, 1e-12));
}

TEST_CASE("PI controller - error order changes reset integral history", "[controller][pi]")
{
    ode::AdaptiveController controller{1.0, 1e-6, 1e-9, 0.0, 100.0, 1, 1.0, 1.0};

    controller.set_attempted_dt(1.0);
    REQUIRE(controller.accept_normalized(0.25));
    controller.set_error_order(2);
    controller.set_attempted_dt(controller.dt());
    REQUIRE(controller.accept_normalized(0.5));

    const double expected = 3.6 * 0.9 * std::sqrt(2.0);
    CHECK_THAT(controller.dt(), WithinAbs(expected, 1e-12));
}

TEST_CASE("PI controller - backward steps keep their direction", "[controller][pi][backward]")
{
    ode::AdaptiveController controller{-1.0, 1e-6, 1e-9, 0.0, 100.0, 1, 1.0, 1.0};

    controller.set_attempted_dt(-1.0);
    REQUIRE(controller.accept_normalized(0.25));
    CHECK_THAT(controller.dt(), WithinAbs(-3.6, 1e-12));
}

TEST_CASE("PI controller - compares rejection and accuracy with I control", "[controller][pi][adaptive]")
{
    auto problem = ode::make_problem([](double, double y) { return -y * y; }, 0.0, 1.0);

    ode::Options i_options;
    i_options.t_end = 1.0;
    i_options.dt = 0.2;
    i_options.rtol = 1e-6;
    i_options.atol = 1e-9;
    auto i_solution = ode::solve_ivp(problem, ode::RK45{}, i_options);

    ode::Options pi_options = i_options;
    pi_options.pi_kp = 0.7;
    pi_options.pi_ki = 0.4;
    auto pi_solution = ode::solve_ivp(problem, ode::RK45{}, pi_options);

    REQUIRE(i_solution.success);
    REQUIRE(pi_solution.success);
    const double i_error = std::abs(i_solution.y.back() - 0.5);
    const double pi_error = std::abs(pi_solution.y.back() - 0.5);
    const double i_rejection_rate = static_cast<double>(i_solution.n_rejected) /
        static_cast<double>(i_solution.n_steps + i_solution.n_rejected);
    const double pi_rejection_rate = static_cast<double>(pi_solution.n_rejected) /
        static_cast<double>(pi_solution.n_steps + pi_solution.n_rejected);
    CHECK(pi_rejection_rate <= i_rejection_rate);
    CHECK(pi_error < i_error);
    CHECK(i_error < 1e-6);
    CHECK(pi_error < 1e-6);
}

TEST_CASE("PI controller - session checkpoints preserve integral history", "[controller][pi][session]")
{
    auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options options;
    options.dt = 0.2;
    options.rtol = 1e-8;
    options.atol = 1e-10;
    options.pi_kp = 0.7;
    options.pi_ki = 0.4;

    auto session = ode::make_integrator(problem, ode::RK45{}, options);
    REQUIRE(session.advance_to(0.2));
    auto saved = session.checkpoint();

    REQUIRE(session.advance_to(0.75));
    const double expected = session.state();
    session.restore(saved);
    REQUIRE(session.advance_to(0.75));
    CHECK_THAT(session.state(), WithinAbs(expected, 1e-14));
}

TEST_CASE("PI controller - invalid gains are rejected", "[options][pi]")
{
    SECTION("negative proportional gain")
    {
        ode::Options options;
        options.pi_kp = -0.1;
        check_invalid_pi_options(options);
    }

    SECTION("negative integral gain")
    {
        ode::Options options;
        options.pi_ki = -0.1;
        check_invalid_pi_options(options);
    }

    SECTION("NaN proportional gain")
    {
        ode::Options options;
        options.pi_kp = std::numeric_limits<double>::quiet_NaN();
        check_invalid_pi_options(options);
    }

    SECTION("infinite integral gain")
    {
        ode::Options options;
        options.pi_ki = std::numeric_limits<double>::infinity();
        check_invalid_pi_options(options);
    }

    SECTION("session validation")
    {
        auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
        ode::Options options;
        options.pi_ki = -1.0;
        auto session = ode::make_integrator(problem, ode::RK45{}, options);
        CHECK_FALSE(session.advance_to(1.0));
        CHECK(session.message() == "Invalid PI controller gains");
    }
}
