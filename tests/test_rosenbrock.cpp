#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN

#include <ode.hpp>
#include <catch2/catch_test_macros.hpp>
#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <string>

TEST_CASE("Rosenbrock stiff nonautonomous relaxation", "[rosenbrock][stiff]")
{
    auto p = ode::make_problem([](double t, double y) {
        return -1000.0 * (y - std::cos(t)) - std::sin(t);
    }, 0.0, 1.0);
    ode::Options o;
    o.dt = 0.05;
    o.t_end = 1.0;
    o.rtol = 1e-6;
    o.atol = 1e-9;

    auto sol = ode::solve_ivp(p, ode::Rosenbrock{}, o);
    REQUIRE(sol.success);
    CHECK(sol.t.back() == 1.0);
    CHECK(std::abs(sol.y.back() - std::cos(1.0)) < 2e-4);
}

TEST_CASE("Rosenbrock Robertson kinetics", "[rosenbrock][stiff]")
{
    using V = Eigen::Vector3d;
    auto p = ode::make_problem([](double, const V& y) -> V {
        const double a = -0.04 * y[0] + 1e4 * y[1] * y[2];
        const double b = 3e7 * y[1] * y[1];
        return V(a, -a - b, b);
    }, 0.0, V(1.0, 0.0, 0.0));
    ode::Options o;
    o.dt = 1e-4;
    o.t_end = 1.0;
    o.rtol = 1e-6;
    o.atol = 1e-10;

    auto sol = ode::solve_ivp(p, ode::Rosenbrock{}, o);
    REQUIRE(sol.success);
    CHECK(std::abs(sol.y.back().sum() - 1.0) < 1e-7);
    CHECK(std::abs(sol.y.back()[0] - 0.9664597373) < 2e-4);
}

TEST_CASE("Rosenbrock second order convergence", "[rosenbrock][convergence]")
{
    auto p = ode::make_problem([](double, double y) { return y; }, 0.0, 1.0);
    ode::RosenbrockStepper<decltype(p)> stepper;

    auto error = [&](double h) {
        double y = 1.0;
        const int n = static_cast<int>(std::lround(1.0 / h));
        for (int i = 0; i < n; ++i) {
            y = stepper.step(p, i * h, y, h).y;
        }
        return std::abs(y - std::exp(1.0));
    };

    const double coarse = error(0.1);
    const double fine = error(0.05);
    const double order = std::log(coarse / fine) / std::log(2.0);
    CHECK(order > 1.7);
    CHECK(order < 2.3);
}

TEST_CASE("Rosenbrock analytic Jacobian uses shared provider", "[rosenbrock][jacobian]")
{
    auto p = ode::make_problem([](double, double y) { return -2.0 * y; }, 0.0, 1.0);
    int calls = 0;
    auto analytic = ode::with_jacobian(p, [&](double, double) {
        ++calls;
        return -2.0;
    });
    ode::Options o;
    o.dt = 0.05;
    o.t_end = 0.5;
    o.rtol = 1e-8;
    o.atol = 1e-10;

    auto sol = ode::solve_ivp(analytic, ode::Rosenbrock{}, o);
    REQUIRE(sol.success);
    CHECK(calls > 0);
    CHECK(std::abs(sol.y.back() - std::exp(-1.0)) < 1e-3);
}

TEST_CASE("Rosenbrock Jacobian dimension mismatch is diagnostic", "[rosenbrock][failure]")
{
    using V = Eigen::Vector2d;
    auto p = ode::make_problem([](double, const V& y) -> V { return -y; }, 0.0, V(1.0, 1.0));
    auto invalid = ode::with_jacobian(p, [](double, const V&) {
        return Eigen::MatrixXd::Identity(1, 1);
    });
    ode::Options o;
    o.dt = 0.01;
    o.t_end = 0.1;

    auto sol = ode::solve_ivp(invalid, ode::Rosenbrock{}, o);
    CHECK_FALSE(sol.success);
    CHECK(sol.message == "Jacobian dimension mismatch");
    CHECK(sol.n_steps == 0);
}

TEST_CASE("Rosenbrock singular factorization is nonretryable", "[rosenbrock][failure]")
{
    auto p = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    const double gamma = 1.0 - 0.7071067811865475244;
    const double singular_jacobian = 1.0 / (gamma * 0.1);
    auto singular = ode::with_jacobian(p, [=](double, double) { return singular_jacobian; });
    ode::RosenbrockStepper<decltype(singular)> stepper;

    auto result = stepper.step(singular, 0.0, 1.0, 0.1);
    CHECK_FALSE(result.error.valid);
    REQUIRE(result.error.failure != nullptr);
    CHECK(std::string(result.error.failure) == "Singular linear factorization");
    CHECK_FALSE(result.error.retryable);
}

TEST_CASE("Rosenbrock dense output through t_eval", "[rosenbrock][dense]")
{
    auto p = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options o;
    o.dt = 0.001;
    o.t_end = 1.0;
    o.t_eval = {0.0, 0.123, 0.567, 1.0};
    o.rtol = 1e-8;
    o.atol = 1e-11;

    auto sol = ode::solve_ivp(p, ode::RosenbrockDense{}, o);
    REQUIRE(sol.success);
    REQUIRE(sol.y.size() == o.t_eval.size());
    for (std::size_t i = 0; i < sol.y.size(); ++i) {
        CHECK(std::abs(sol.y[i] - std::exp(-o.t_eval[i])) < 1e-5);
    }
}

TEST_CASE("Rosenbrock backward integration", "[rosenbrock][backward]")
{
    auto p = ode::make_problem([](double, double y) { return -y; }, 1.0, std::exp(-1.0));
    ode::Options o;
    o.dt = -0.01;
    o.t_end = 0.0;
    o.rtol = 1e-7;
    o.atol = 1e-10;

    auto sol = ode::solve_ivp(p, ode::Rosenbrock{}, o);
    REQUIRE(sol.success);
    CHECK(std::abs(sol.y.back() - 1.0) < 1e-4);
}

TEST_CASE("Rosenbrock rejected steps are reduced", "[rosenbrock][adaptive]")
{
    auto p = ode::make_problem([](double, double y) { return -y * y * y; }, 0.0, 1.0);
    ode::Options o;
    o.dt = 0.5;
    o.t_end = 1.0;
    o.rtol = 1e-8;
    o.atol = 1e-12;
    o.max_steps = 10000;

    auto sol = ode::solve_ivp(p, ode::Rosenbrock{}, o);
    REQUIRE(sol.success);
    CHECK(sol.n_rejected > 0);
}

TEST_CASE("Rosenbrock nonfinite RHS fails", "[rosenbrock][failure]")
{
    auto p = ode::make_problem([](double, double) {
        return std::numeric_limits<double>::quiet_NaN();
    }, 0.0, 1.0);
    ode::Options o;
    o.dt = 0.01;
    o.dt_min = 0.001;
    o.max_steps = 20;

    auto sol = ode::solve_ivp(p, ode::Rosenbrock{}, o);
    CHECK_FALSE(sol.success);
    CHECK(sol.message == "Non-finite RHS");
    CHECK(sol.n_steps == 0);
}

#endif
