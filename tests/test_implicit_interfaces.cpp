#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN

#include <ode.hpp>
#include <catch2/catch_test_macros.hpp>
#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <string>

TEST_CASE("Implicit interfaces - analytic provider is shared by implicit steppers", "[implicit][jacobian]")
{
    auto problem = ode::make_problem([](double, double y) { return -2.0 * y; }, 0.0, 1.0);
    int calls = 0;
    auto analytic = ode::with_jacobian(problem, [&](double, double) {
        ++calls;
        return -2.0;
    });

    ode::Options options;
    options.dt = 0.05;
    options.t_end = 0.5;
    options.rtol = 1e-8;
    options.atol = 1e-10;

    auto bdf = ode::solve_ivp(analytic, ode::BDF{}, options);
    auto radau = ode::solve_ivp(analytic, ode::RadauIIA{}, options);

    REQUIRE(bdf.success);
    REQUIRE(radau.success);
    CHECK(calls > 0);
    CHECK(std::abs(bdf.y.back() - std::exp(-1.0)) < 1e-3);
    CHECK(std::abs(radau.y.back() - std::exp(-1.0)) < 1e-3);
}

TEST_CASE("Implicit interfaces - Jacobian dimension mismatch is diagnostic", "[implicit][failure]")
{
    using V = Eigen::Vector2d;
    auto problem = ode::make_problem([](double, const V& y) -> V { return -y; }, 0.0, V(1.0, 1.0));
    auto invalid = ode::with_jacobian(problem, [](double, const V&) {
        return Eigen::MatrixXd::Identity(1, 1);
    });

    ode::Options options;
    options.dt = 0.01;
    options.t_end = 0.1;

    SECTION("BDF")
    {
        auto solution = ode::solve_ivp(invalid, ode::BDF{}, options);
        CHECK_FALSE(solution.success);
        CHECK(solution.message == "Jacobian dimension mismatch");
        CHECK(solution.n_steps == 0);
    }

    SECTION("Radau IIA")
    {
        auto solution = ode::solve_ivp(invalid, ode::RadauIIA{}, options);
        CHECK_FALSE(solution.success);
        CHECK(solution.message == "Jacobian dimension mismatch");
        CHECK(solution.n_steps == 0);
    }
}

TEST_CASE("Implicit interfaces - nonfinite Jacobian is diagnostic", "[implicit][failure]")
{
    auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    auto invalid = ode::with_jacobian(problem, [](double, double) {
        return std::numeric_limits<double>::quiet_NaN();
    });
    ode::Options options;
    options.dt = 0.01;
    options.t_end = 0.1;

    auto solution = ode::solve_ivp(invalid, ode::RadauIIA{}, options);

    CHECK_FALSE(solution.success);
    CHECK(solution.message == "Non-finite Jacobian");
    CHECK(solution.n_steps == 0);
}

TEST_CASE("Implicit interfaces - singular factorization is nonretryable", "[implicit][failure]")
{
    auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    auto singular = ode::with_jacobian(problem, [](double, double) { return 10.0; });
    ode::BDFStepper<decltype(singular)> stepper;

    auto result = stepper.step(singular, 0.0, 1.0, 0.1);

    CHECK_FALSE(result.error.valid);
    REQUIRE(result.error.failure != nullptr);
    CHECK(std::string(result.error.failure) == "Singular linear factorization");
    CHECK_FALSE(result.error.retryable);
}

TEST_CASE("Implicit interfaces - nonlinear failure is retryable", "[implicit][failure]")
{
    auto problem = ode::make_problem([](double, double y) { return std::exp(y); }, 0.0, 1.0);
    ode::BDFStepper<decltype(problem)> stepper;

    auto result = stepper.step(problem, 0.0, 1.0, 1.0);

    CHECK_FALSE(result.error.valid);
    REQUIRE(result.error.failure != nullptr);
    CHECK(std::string(result.error.failure) == "Nonlinear iteration did not converge");
    CHECK(result.error.retryable);
    CHECK(result.error.iterations == 20);
}

#endif
