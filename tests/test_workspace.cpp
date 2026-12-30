#include <catch2/catch_test_macros.hpp>

#include "ode/steppers/workspace.hpp"
#include "test_problems.hpp"

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include "ode.hpp"
#include "ode/eigen/state_codec.hpp"
#include <Eigen/Dense>
#endif

TEST_CASE("Workspace - scaled accumulation preserves generic state values", "[workspace][rk]")
{
    double scalar = 1.0;
    ode::stepper::add_scaled(scalar, 0.5, 2.0);
    CHECK(scalar == 2.0);

    ode::test::State2D target{1.0, 2.0};
    const ode::test::State2D increment{3.0, 4.0};
    ode::stepper::add_scaled(target, 0.5, increment);
    CHECK(target.x == 2.5);
    CHECK(target.v == 4.0);
}

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
TEST_CASE("Workspace - Eigen packing and accumulation reuse storage", "[workspace][eigen]")
{
    using Vec = Eigen::VectorXd;
    Vec state(2);
    state << 1.0, 2.0;
    Vec packed(2);
    const double* packed_data = packed.data();

    ode::eigen::StateCodec::pack_into(state, packed);
    CHECK(packed.data() == packed_data);
    CHECK(packed[0] == 1.0);
    CHECK(packed[1] == 2.0);

    state << 3.0, 4.0;
    ode::eigen::StateCodec::pack_into(state, packed);
    CHECK(packed.data() == packed_data);
    CHECK(packed[0] == 3.0);
    CHECK(packed[1] == 4.0);

    Vec target = Vec::Ones(2);
    const Vec increment = Vec::Constant(2, 2.0);
    const double* target_data = target.data();
    ode::stepper::add_scaled(target, 0.5, increment);
    CHECK(target.data() == target_data);
    CHECK(target[0] == 2.0);
    CHECK(target[1] == 2.0);

    using Augmented = ode::AugmentedState<Vec>;
    Augmented augmented_target{Vec::Ones(2), Vec::Constant(2, 2.0)};
    const Augmented augmented_increment{Vec::Constant(2, 2.0), Vec::Constant(2, 4.0)};
    const double* augmented_y_data = augmented_target.y.data();
    const double* augmented_yp_data = augmented_target.yp.data();
    ode::stepper::add_scaled(augmented_target, 0.5, augmented_increment);
    CHECK(augmented_target.y.data() == augmented_y_data);
    CHECK(augmented_target.yp.data() == augmented_yp_data);
    CHECK(augmented_target.y[0] == 2.0);
    CHECK(augmented_target.yp[0] == 4.0);
}

namespace {

template<typename Method>
void check_implicit_workspace_replay(Method method)
{
    using Vec = Eigen::VectorXd;
    Vec initial = Vec::Ones(2);
    auto problem = ode::make_problem([](double, const Vec& y) -> Vec { return -y; }, 0.0, initial);
    ode::Options options;
    options.dt = 0.05;
    options.rtol = 1e-6;
    options.atol = 1e-9;

    auto session = ode::make_integrator(problem, method, options);
    REQUIRE(session.advance_to(0.2));
    auto saved = session.checkpoint();
    REQUIRE(session.advance_to(0.5));
    const Vec expected = session.state();

    session.restore(saved);
    REQUIRE(session.advance_to(0.5));
    CHECK(session.state().isApprox(expected, 1e-12));
}

}

TEST_CASE("Workspace - implicit checkpoints preserve work storage", "[workspace][session][eigen]")
{
    SECTION("Rosenbrock") {
        check_implicit_workspace_replay(ode::Rosenbrock{});
    }
    SECTION("Radau IIA") {
        check_implicit_workspace_replay(ode::RadauIIA{});
    }
}
#endif
