#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <cmath>

#include "ode.hpp"

using Catch::Matchers::WithinAbs;

struct SessionDecay {
    double lambda = 1.0;

    double operator()(double, double y) const { return -lambda * y; }
};

struct SessionDiscontinuousDecay {
    double switch_time = 0.5;

    double operator()(double t, double y) const {
        return t < switch_time ? -y : -2.0 * y;
    }
};

TEST_CASE("Session - fixed steps advance to successive deadlines", "[session][fixed]")
{
    auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options options;
    options.dt = 0.1;
    options.t_end = 1.0;

    auto session = ode::make_integrator(problem, ode::RK4{}, options);

    REQUIRE(session.advance_to(0.3));
    CHECK(session.time() == 0.3);
    CHECK_THAT(session.state(), WithinAbs(std::exp(-0.3), 1e-5));

    REQUIRE(session.advance_to(0.55));
    CHECK(session.time() == 0.55);
    CHECK_THAT(session.state(), WithinAbs(std::exp(-0.55), 1e-5));

    REQUIRE(session.advance_to(0.55));
    CHECK(session.n_steps() == 0);

    REQUIRE(session.advance_to(1.0));
    CHECK(session.time() == 1.0);
    CHECK_THAT(session.state(), WithinAbs(std::exp(-1.0), 1e-5));
}

TEST_CASE("Session - adaptive checkpoints replay controller history", "[session][adaptive]")
{
    auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options options;
    options.dt = 0.2;
    options.rtol = 1e-10;
    options.atol = 1e-12;

    auto session = ode::make_integrator(problem, ode::RK45{}, options);
    REQUIRE(session.advance_to(0.2));

    const double saved_state = session.state();
    const double saved_next_step = session.next_step();
    auto saved = session.checkpoint();

    REQUIRE(session.advance_to(0.75));
    const double first_state = session.state();

    session.restore(saved);
    CHECK(session.time() == 0.2);
    CHECK(session.state() == saved_state);
    CHECK(session.next_step() == saved_next_step);

    REQUIRE(session.advance_to(0.75));
    CHECK(session.time() == 0.75);
    CHECK_THAT(session.state(), WithinAbs(first_state, 1e-14));

    REQUIRE(session.advance_to(1.0));
    CHECK_THAT(session.state(), WithinAbs(std::exp(-1.0), 1e-6));
}

TEST_CASE("Session - reset accepts new inputs and restarts history", "[session][reset]")
{
    auto problem = ode::make_problem(SessionDecay{}, 0.0, 1.0);
    ode::Options options;
    options.dt = 0.1;
    options.rtol = 1e-9;
    options.atol = 1e-11;

    auto session = ode::make_integrator(problem, ode::RK45{}, options);
    REQUIRE(session.advance_to(0.4));

    auto changed = ode::make_problem(SessionDecay{2.0}, 0.4, 2.0);
    REQUIRE(session.reset(changed));
    REQUIRE(session.advance_to(0.8));

    auto fresh = ode::make_integrator(changed, ode::RK45{}, options);
    REQUIRE(fresh.advance_to(0.8));

    CHECK(session.time() == 0.8);
    CHECK_THAT(session.state(), WithinAbs(fresh.state(), 1e-12));
    CHECK(session.n_steps() == fresh.n_steps());
}

TEST_CASE("Session - reset handles a discontinuous input", "[session][reset][discontinuous]")
{
    auto problem = ode::make_problem(SessionDiscontinuousDecay{}, 0.0, 1.0);
    ode::Options options;
    options.dt = 0.05;
    options.rtol = 1e-9;
    options.atol = 1e-11;

    auto session = ode::make_integrator(problem, ode::RK45{}, options);
    REQUIRE(session.advance_to(0.5));
    const double discontinuity_state = session.state();

    REQUIRE(session.reset(0.5, discontinuity_state));
    REQUIRE(session.advance_to(0.8));

    auto fresh_problem = ode::make_problem(SessionDiscontinuousDecay{},
                                           0.5, discontinuity_state);
    auto fresh = ode::make_integrator(fresh_problem, ode::RK45{}, options);
    REQUIRE(fresh.advance_to(0.8));

    CHECK(session.time() == 0.8);
    CHECK_THAT(session.state(), WithinAbs(fresh.state(), 1e-12));
}

TEST_CASE("Session - failure preserves the last accepted state", "[session][failure]")
{
    auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options options;
    options.dt = 0.1;
    options.max_steps = 1;

    auto session = ode::make_integrator(problem, ode::RK4{}, options);

    CHECK_FALSE(session.advance_to(0.5));
    CHECK_FALSE(session.success());
    CHECK(session.message() == "Max step attempts reached");
    CHECK(session.time() == 0.1);
    CHECK_THAT(session.state(), WithinAbs(std::exp(-0.1), 1e-5));
}

TEST_CASE("Session - backward deadlines use the signed step direction", "[session][backward]")
{
    auto problem = ode::make_problem([](double, double y) { return -y; },
                                     1.0, std::exp(-1.0));
    ode::Options options;
    options.dt = -0.1;
    options.t_end = 0.0;

    auto session = ode::make_integrator(problem, ode::RK4{}, options);

    REQUIRE(session.advance_to(0.7));
    CHECK(session.time() == 0.7);
    CHECK_THAT(session.state(), WithinAbs(std::exp(-0.7), 1e-5));

    REQUIRE(session.advance_to(0.2));
    CHECK(session.time() == 0.2);
    CHECK_THAT(session.state(), WithinAbs(std::exp(-0.2), 1e-5));
}

TEST_CASE("Session - separable problems preserve augmented state", "[session][second-order]")
{
    auto problem = ode::make_separable([](const double& x) { return -x; },
                                       1.0, 0.0, 0.0);
    ode::Options options;
    options.dt = 0.01;

    auto session = ode::make_integrator(problem, ode::Verlet{}, options);
    REQUIRE(session.advance_to(0.5));

    CHECK(session.time() == 0.5);
    CHECK_THAT(session.state().y, WithinAbs(std::cos(0.5), 1e-4));
    CHECK_THAT(session.state().yp, WithinAbs(-std::sin(0.5), 1e-4));

    auto saved = session.checkpoint();
    REQUIRE(session.advance_to(0.8));
    session.restore(saved);
    CHECK(session.time() == 0.5);
    CHECK(session.state().y == saved.state.y);
    CHECK(session.state().yp == saved.state.yp);
}

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
TEST_CASE("Session - BDF checkpoints preserve multistep history", "[session][bdf]")
{
    auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
    ode::Options options;
    options.dt = 0.05;
    options.rtol = 1e-8;
    options.atol = 1e-10;

    auto session = ode::make_integrator(problem, ode::BDF{}, options);
    REQUIRE(session.advance_to(0.2));
    auto saved = session.checkpoint();

    REQUIRE(session.advance_to(0.5));
    const double expected = session.state();

    session.restore(saved);
    REQUIRE(session.advance_to(0.5));
    CHECK_THAT(session.state(), WithinAbs(expected, 1e-12));
}
#endif

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
/**
 * @~english
 * @test Advance dynamic vectors of two different sizes across two deadlines.
 * @~french
 * @test Intégrer deux tailles de vecteurs dynamiques sur deux échéances.
 * @~
 */
TEST_CASE("Session - DOP853 preserves dynamic state dimensions", "[session][dop853][eigen]")
{
    using Vector = Eigen::VectorXd;
    for (int n : {1, 5}) {
        CAPTURE(n);
        Vector initial = Vector::LinSpaced(n, 1., n);
        auto problem = ode::make_problem(
            [](double, const Vector& y) -> Vector { return -y; }, 0., initial);
        ode::Options options;
        options.dt = 0.05;
        options.t_end = 0.2;
        auto session = ode::make_integrator(problem, ode::DOP853{}, options);
        for (double t : {0.1, 0.2}) {
            REQUIRE(session.advance_to(t));
            REQUIRE(session.state().size() == n);
            CHECK(session.state().isApprox(initial * std::exp(-t), 1e-10));
        }
    }
}
#endif
