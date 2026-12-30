#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include <ode/steppers/bdf_stepper.hpp>
#include <catch2/catch_test_macros.hpp>

namespace {
struct AugmentedProblem {
    using state_type = ode::AugmentedState<Eigen::Vector2d>;

    state_type f(double,const state_type& y) const { return -1. * y; }
};
} // namespace

TEST_CASE("BDF header works on its own with augmented states", "[stiff]") {
    using Stepper = ode::BDFStepper<AugmentedProblem>;
    using Vec = Eigen::Vector2d;
    const AugmentedProblem::state_type y{Vec(1.,-2.),Vec(3.,-4.)};
    const AugmentedProblem::state_type prototype{Vec::Zero(),Vec::Zero()};

    const auto packed=Stepper::pack(y);
    REQUIRE(packed.size()==4);
    CHECK(packed[0]==1.);
    CHECK(packed[1]==-2.);
    CHECK(packed[2]==3.);
    CHECK(packed[3]==-4.);
    const auto restored=Stepper::unpack(packed,prototype);
    CHECK(restored.y==y.y);
    CHECK(restored.yp==y.yp);

    Stepper stepper;
    const auto result=stepper.step(AugmentedProblem{},0.,y,0.125);
    REQUIRE(result.error.valid);
    CHECK(result.y.y.isApprox(y.y / 1.125));
    CHECK(result.y.yp.isApprox(y.yp / 1.125));
}
#endif // ODE_WITH_EIGEN