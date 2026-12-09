#ifdef ODE_WITH_EIGEN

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

TEST_CASE("Radau IIA analytic Jacobian matches numerical Jacobian", "[radau]") {
    using V=Eigen::Vector2d;
    auto p=ode::make_problem([](double,const V& y)->V {
        return V(-100*y[0],-y[1]);
    },0.,V(1,1));
    int calls=0;
    auto analytic=ode::with_radau_jacobian(p,[&](double,const V&) {
        ++calls;
        Eigen::Matrix2d j;
        j << -100,0,0,-1;
        return j;
    });
    ode::Options o;
    o.t_end=1.; o.rtol=1e-7; o.atol=1e-10;
    auto a=ode::solve_ivp(analytic,ode::RadauIIA{},o);
    auto b=ode::solve_ivp(p,ode::RadauIIA{},o);
    REQUIRE(a.success);
    REQUIRE(b.success);
    CHECK(calls>0);
    CHECK((a.y.back()-b.y.back()).norm()<1e-7);
    CHECK(std::abs(a.y.back()[1]-std::exp(-1.))<1e-7);
}

TEST_CASE("Radau IIA stiff van der Pol oscillator", "[radau]") {
    using V=Eigen::Vector2d;
    constexpr double mu=1000.;
    auto p=ode::make_problem([](double,const V& y)->V {
        return V(y[1],mu*(1-y[0]*y[0])*y[1]-y[0]);
    },0.,V(2,0));
    auto analytic=ode::with_radau_jacobian(p,[](double,const V& y) {
        Eigen::Matrix2d j;
        j << 0,1,-2*mu*y[0]*y[1]-1,mu*(1-y[0]*y[0]);
        return j;
    });
    ode::Options o;
    o.dt=1e-4; o.t_end=2.; o.rtol=1e-8; o.atol=1e-11;
    auto sol=ode::solve_ivp(analytic,ode::RadauIIA{},o);
    REQUIRE(sol.success);
    CHECK(std::abs(sol.y.back()[0]-1.9986661474)<2e-7);
    CHECK(std::abs(sol.y.back()[1]+0.000667408)<2e-8);
}

TEST_CASE("Radau IIA rejects nonfinite RHS", "[radau]") {
    auto p=ode::make_problem([](double,double) {
        return std::numeric_limits<double>::quiet_NaN();
    },0.,1.);
    ode::Options o;
    o.dt=.01; o.dt_min=.001; o.max_steps=20;
    auto sol=ode::solve_ivp(p,ode::RadauIIA{},o);
    CHECK_FALSE(sol.success);
    CHECK(sol.n_steps==0);
}

#endif // ODE_WITH_EIGEN
