#include <ode.hpp>
#include <catch2/catch_test_macros.hpp>
#include <Eigen/Dense>
#include <cmath>

TEST_CASE("Radau IIA integrates stiff scalar relaxation", "[radau]") {
    auto p=ode::make_problem([](double t,double y) {
        return -1000*(y-std::cos(t))-std::sin(t);
    },0.,1.);
    ode::Options o;
    o.dt=.05; o.t_end=1.; o.rtol=1e-7; o.atol=1e-9;
    auto sol=ode::solve_ivp(p,ode::RadauIIA{},o);
    REQUIRE(sol.success);
    CHECK(sol.t.back()==1.);
    CHECK(std::abs(sol.y.back()-std::cos(1.))<1e-6);
}
TEST_CASE("Radau IIA fifth order on smooth scalar problem", "[radau]") {
    auto p=ode::make_problem([](double,double y){return y;},0.,1.);
    ode::RadauIIAStepper<decltype(p)> stepper;
    auto error=[&](double h) {
        double y=1.;
        int n=static_cast<int>(1/h);
        for(int i=0;i<n;++i) y=stepper.step(p,i*h,y,h).y;
        return std::abs(y-std::exp(1.));
    };
    CHECK(error(.25)>20*error(.125));
}
TEST_CASE("Radau IIA Robertson kinetics", "[radau]") {
    using V=Eigen::Vector3d;
    auto p=ode::make_problem([](double,const V& y)->V {
        double a=-.04*y[0]+1e4*y[1]*y[2], b=3e7*y[1]*y[1];
        return V(a,-a-b,b);
    },0.,V(1,0,0));
    ode::Options o;
    o.dt=1e-4; o.t_end=1.; o.rtol=1e-7; o.atol=1e-10;
    auto sol=ode::solve_ivp(p,ode::RadauIIA{},o);
    REQUIRE(sol.success);
    CHECK(std::abs(sol.y.back().sum()-1.)<1e-9);
    CHECK(std::abs(sol.y.back()[0]-.9664597373)<1e-6);
}
TEST_CASE("Radau IIA dense collocation output", "[radau]") {
    auto p=ode::make_problem([](double,double y){return -y;},0.,1.);
    ode::Options o;
    o.dt=.01; o.t_end=1.; o.t_eval={0.,.123,.567,1.};
    auto sol=ode::solve_ivp(p,ode::RadauIIADense{},o);
    REQUIRE(sol.success);
    REQUIRE(sol.y.size()==o.t_eval.size());
    for(size_t i=0;i<sol.y.size();++i)
        CHECK(std::abs(sol.y[i]-std::exp(-o.t_eval[i]))<1e-5);
}
