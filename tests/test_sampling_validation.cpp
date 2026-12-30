#include <catch2/catch_test_macros.hpp>

#include <limits>

#include "ode.hpp"

namespace {

void check_invalid_sampling(ode::Options opts, const char* message)
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    auto sol = ode::solve_ivp(prob, ode::RK45Dense{}, opts);

    CHECK_FALSE(sol.success);
    CHECK(sol.message == message);
    CHECK(sol.y.empty());
}

} // namespace

TEST_CASE("Sampling - invalid epochs are rejected", "[sampling][regression]")
{
    SECTION("unsorted epochs")
    {
        ode::Options opts;
        opts.t_eval = {0.5, 0.2};
        check_invalid_sampling(opts, "Sampling epochs not sorted");
    }

    SECTION("epoch below initial time")
    {
        ode::Options opts;
        opts.t_eval = {-0.1, 0.5};
        check_invalid_sampling(opts, "Sampling epochs out of bounds");
    }

    SECTION("epoch above final time")
    {
        ode::Options opts;
        opts.t_eval = {0.5, 1.5};
        check_invalid_sampling(opts, "Sampling epochs out of bounds");
    }

    SECTION("NaN epoch")
    {
        ode::Options opts;
        opts.t_eval = {0.5, std::numeric_limits<double>::quiet_NaN()};
        check_invalid_sampling(opts, "Invalid sampling epoch");
    }
}

TEST_CASE("Sampling - valid epochs are complete", "[sampling][regression]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);

    ode::Options opts;
    opts.t_end = 1.0;
    opts.dt = 0.1;
    opts.rtol = 1e-8;
    opts.atol = 1e-10;
    opts.t_eval = {0.0, 0.5, 1.0};

    auto sol = ode::solve_ivp(prob, ode::RK45Dense{}, opts);

    REQUIRE(sol.success);
    REQUIRE(sol.t.size() == opts.t_eval.size());
    CHECK(sol.t == opts.t_eval);
}

TEST_CASE("Sampling - incomplete epochs are reported", "[sampling][regression]")
{
    auto prob = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    using Problem = decltype(prob);

    ode::EulerStepper<Problem> stepper;
    ode::FixedController controller{0.1};
    ode::TEvalSampler<double> sampler({2.0});

    auto sol = ode::integrate(prob, stepper, controller, sampler, 1.0);

    CHECK_FALSE(sol.success);
    CHECK(sol.message == "Missing requested sampling epochs");
    CHECK(sol.n_steps > 0);
}
