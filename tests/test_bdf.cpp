#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include <ode.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <vector>
TEST_CASE("BDF stiff nonautonomous relaxation","[stiff]") {
    auto p=ode::make_problem([](double t,double y){return -1000*(y-std::cos(t))-std::sin(t);},0.,1.);
    ode::Options o; o.dt=.05; o.t_end=1.; o.rtol=1e-6; o.atol=1e-9;
    auto sol=ode::solve_ivp(p,ode::BDF{},o);
    REQUIRE(sol.success);
    CHECK(sol.t.back()==1.);
    CHECK(std::abs(sol.y.back()-std::cos(1.))<2e-4);
}
TEST_CASE("BDF Robertson kinetics","[stiff]") {
    using V=Eigen::Vector3d;
    auto p=ode::make_problem([](double,const V& y)->V {
        double a=-.04*y[0]+1e4*y[1]*y[2],b=3e7*y[1]*y[1];
        return V(a,-a-b,b);
    },0.,V(1,0,0));
    ode::Options o; o.dt=1e-4; o.t_end=1.; o.rtol=1e-6; o.atol=1e-10;
    auto sol=ode::solve_ivp(p,ode::BDF{},o);
    REQUIRE(sol.success);
    CHECK(std::abs(sol.y.back().sum()-1.)<1e-7);
    CHECK(std::abs(sol.y.back()[0]-.9664597373)<2e-4);
}
TEST_CASE("BDF nonfinite RHS fails","[stiff]") {
    auto p=ode::make_problem([](double,double){return std::numeric_limits<double>::quiet_NaN();},0.,1.);
    ode::Options o; o.dt=.01; o.dt_min=.001; o.max_steps=20;
    auto sol=ode::solve_ivp(p,ode::BDF{},o);
    CHECK_FALSE(sol.success);
    CHECK(sol.n_steps==0);
}
namespace {

double bdf_test_product(const std::vector<double>& nodes, double time, int skip = -1) {
    double value = 1.0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        if (static_cast<int>(i) != skip) value *= time - nodes[i];
    }
    return value;
}

double bdf_test_product_derivative(const std::vector<double>& nodes, double time) {
    double value = 0.0;
    for (std::size_t i = 0; i < nodes.size(); ++i) {
        value += bdf_test_product(nodes, time, static_cast<int>(i));
    }
    return value;
}

void check_bdf_manufactured_order(int order, double direction) {
    std::vector<double> startup;
    for (int i = 0; i < order - 1; ++i) {
        startup.push_back(direction * (i % 2 == 0 ? 0.08 : 0.11));
    }

    std::vector<double> nodes{0.0};
    for (double h : startup) nodes.push_back(nodes.back() + h);
    const double next_step = direction * 0.1;
    bool use_polynomial_rhs = false;

    auto rhs = [&](double time, double) {
        return use_polynomial_rhs ? 1.0 + bdf_test_product_derivative(nodes, time) : 1.0;
    };
    auto problem = ode::make_problem(rhs, 0.0, 0.0);
    ode::BDFStepper<decltype(problem)> stepper;

    double time = 0.0;
    double state = 0.0;
    for (double h : startup) {
        auto result = stepper.step(problem, time, state, h);
        REQUIRE(result.error.valid);
        stepper.accept();
        time += h;
        state = result.y;
    }

    use_polynomial_rhs = true;
    auto result = stepper.step(problem, time, state, next_step);
    REQUIRE(result.error.valid);
    CHECK(stepper.error_order() == order);
    const double endpoint = time + next_step;
    const double expected = endpoint + bdf_test_product(nodes, endpoint);
    CHECK(std::abs(result.y - expected) < 1e-10);
}

}

TEST_CASE("BDF high orders use exact variable-step history", "[stiff][bdf]") {
    for (int order = 3; order <= 5; ++order) {
        for (double direction : {1.0, -1.0}) {
            check_bdf_manufactured_order(order, direction);
        }
    }
}

TEST_CASE("BDF falls back to a lower order for invalid step ratios", "[stiff][bdf]") {
    bool use_polynomial_rhs = false;
    auto problem = ode::make_problem([&](double time, double) {
        if (!use_polynomial_rhs) return 1.0;
        return 1.0 + (time - 0.05) + (time - 0.25);
    }, 0.0, 0.0);
    ode::BDFStepper<decltype(problem)> stepper;
    double time = 0.0;
    double state = 0.0;

    for (double h : {0.05, 0.2}) {
        auto result = stepper.step(problem, time, state, h);
        REQUIRE(result.error.valid);
        stepper.accept();
        time += h;
        state = result.y;
    }

    use_polynomial_rhs = true;
    auto result = stepper.step(problem, time, state, 0.1);
    REQUIRE(result.error.valid);
    CHECK(stepper.error_order() == 2);
    const double endpoint = time + 0.1;
    const double expected = endpoint + (endpoint - 0.05) * (endpoint - 0.25);
    CHECK(std::abs(result.y - expected) < 1e-10);
}

TEST_CASE("BDF rejected attempts preserve multistep history", "[stiff][bdf]") {
    auto problem = ode::make_problem([](double, double) { return 1.0; }, 0.0, 0.0);
    ode::BDFStepper<decltype(problem)> stepper;
    double time = 0.0;
    double state = 0.0;

    for (int i = 0; i < 2; ++i) {
        auto result = stepper.step(problem, time, state, 0.1);
        REQUIRE(result.error.valid);
        stepper.accept();
        time += 0.1;
        state = result.y;
    }

    auto attempted = stepper.step(problem, time, state, 0.1);
    REQUIRE(attempted.error.valid);
    CHECK(stepper.error_order() == 3);
    stepper.reject();

    auto retry = stepper.step(problem, time, state, 0.1);
    REQUIRE(retry.error.valid);
    CHECK(stepper.error_order() == 3);
    CHECK(std::abs(retry.y - attempted.y) < 1e-14);

    stepper.accept();
    auto next = stepper.step(problem, time + 0.1, retry.y, 0.1);
    REQUIRE(next.error.valid);
    CHECK(stepper.error_order() == 4);
}

#endif
