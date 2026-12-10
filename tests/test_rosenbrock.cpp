#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include <ode.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
TEST_CASE("Rosenbrock stiff nonautonomous relaxation","[stiff]") {
    auto p=ode::make_problem([](double t,double y){return -1000*(y-std::cos(t))-std::sin(t);},0.,1.);
    ode::Options o; o.dt=.05; o.t_end=1.; o.rtol=1e-6; o.atol=1e-9;
    auto sol=ode::solve_ivp(p,ode::Rosenbrock{},o);
    REQUIRE(sol.success);
    CHECK(sol.t.back()==1.);
    CHECK(std::abs(sol.y.back()-std::cos(1.))<2e-4);
}
TEST_CASE("Rosenbrock Robertson kinetics","[stiff]") {
    using V=Eigen::Vector3d;
    auto p=ode::make_problem([](double,const V& y)->V {
        double a=-.04*y[0]+1e4*y[1]*y[2],b=3e7*y[1]*y[1];
        return V(a,-a-b,b);
    },0.,V(1,0,0));
    ode::Options o; o.dt=1e-4; o.t_end=1.; o.rtol=1e-6; o.atol=1e-10;
    auto sol=ode::solve_ivp(p,ode::Rosenbrock{},o);
    REQUIRE(sol.success);
    CHECK(std::abs(sol.y.back().sum()-1.)<1e-7);
    CHECK(std::abs(sol.y.back()[0]-.9664597373)<2e-4);
}
TEST_CASE("Rosenbrock nonfinite RHS fails","[stiff]") {
    auto p=ode::make_problem([](double,double){return std::numeric_limits<double>::quiet_NaN();},0.,1.);
    ode::Options o; o.dt=.01; o.dt_min=.001; o.max_steps=20;
    auto sol=ode::solve_ivp(p,ode::Rosenbrock{},o);
    CHECK_FALSE(sol.success);
    CHECK(sol.n_steps==0);
}
#endif
