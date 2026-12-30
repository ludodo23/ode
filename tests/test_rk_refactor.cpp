#include <array>
#include <cmath>
#include <cstddef>

#include <catch2/catch_test_macros.hpp>

#include "ode.hpp"
#include "test_problems.hpp"

namespace {

struct CountingDecay {
    int* evaluations;

    double operator()(double, double y) const
    {
        ++*evaluations;
        return -y;
    }
};

struct MidpointTableau : ode::ButcherTableau<MidpointTableau, 2> {
    static constexpr std::size_t stages = 2;
    static constexpr std::array<double, 2> c = {0.0, 0.5};
    static constexpr std::array<std::array<double, 2>, 2> a = {{
        {{0.0, 0.0}},
        {{0.5, 0.0}}
    }};
    static constexpr std::array<double, 2> b = {0.0, 1.0};
};

template<typename Tableau>
void check_tableau_rows()
{
    const auto& c = Tableau::c_values();
    const auto& a = Tableau::a_values();
    for (std::size_t i = 0; i < Tableau::stages; ++i) {
        double sum = 0.0;
        for (std::size_t j = 0; j < i; ++j) {
            sum += a[i][j];
        }
        CHECK(std::abs(c[i] - sum) < 1e-12);
    }
}

}

TEST_CASE("RK - Butcher tableau drives explicit steppers", "[rk][refactor]")
{
    auto prob = ode::make_problem(ode::test::ExponentialDecay{}, 0.0, 1.0);
    using Problem = decltype(prob);

    ode::ExplicitRKStepper<Problem, MidpointTableau> stepper;
    ode::FixedController controller{0.001};
    ode::BasicSampler<double> sampler;
    auto sol = ode::integrate(prob, stepper, controller, sampler, 1.0);

    REQUIRE(sol.success);
    CHECK(std::abs(sol.y.back() - std::exp(-1.0)) < 1e-5);
    CHECK(MidpointTableau::stage_count == 2);
    CHECK(MidpointTableau::c_values()[1] == 0.5);
}

TEST_CASE("RK - Butcher rows are consistent", "[rk][refactor]")
{
    check_tableau_rows<ode::EulerTableau>();
    check_tableau_rows<ode::RK2Tableau>();
    check_tableau_rows<ode::RK4Tableau>();
    check_tableau_rows<ode::RK23Tableau<double>>();
    check_tableau_rows<ode::RK45Tableau<double>>();
}

TEST_CASE("RK - integration reuses an accepted FSAL stage", "[rk][fsal][refactor]")
{
    int evaluations = 0;
    auto prob = ode::make_problem([&evaluations](double, double y) {
        ++evaluations;
        return -y;
    }, 0.0, 1.0);

    using Stepper = ode::RK23Stepper<decltype(prob)>;
    Stepper stepper;
    ode::AdaptiveController controller{0.05, 1e6, 1e6, 0.05, 0.05, 3};
    ode::BasicSampler<double> sampler;
    auto sol = ode::integrate(prob, stepper, controller, sampler, 0.1);

    REQUIRE(sol.success);
    CHECK(sol.n_steps == 2);
    CHECK(evaluations == 7);
}

TEST_CASE("RK - rejected steps invalidate FSAL reuse", "[rk][fsal][refactor]")
{
    int evaluations = 0;
    auto prob = ode::make_problem([&evaluations](double, double y) {
        ++evaluations;
        return -y;
    }, 0.0, 1.0);

    using Stepper = ode::RK23Stepper<decltype(prob)>;
    Stepper stepper;
    auto first = stepper.step(prob, 0.0, 1.0, 0.05);
    REQUIRE(std::isfinite(first.y));
    REQUIRE(evaluations == 4);

    stepper.reject();
    auto retry = stepper.step(prob, 0.0, 1.0, 0.025);
    CHECK(std::isfinite(retry.y));
    CHECK(evaluations == 8);
}

TEST_CASE("RK - session preserves FSAL workspace across checkpoints", "[rk][fsal][session][refactor]")
{
    int evaluations = 0;
    auto prob = ode::make_problem(CountingDecay{&evaluations}, 0.0, 1.0);

    ode::Options options;
    options.dt = 0.05;
    options.rtol = 1e6;
    options.atol = 1e6;
    options.dt_min = 0.05;
    options.dt_max = 0.05;

    auto session = ode::make_integrator(prob, ode::RK23{}, options);
    REQUIRE(session.advance_to(0.05));
    REQUIRE(evaluations == 4);
    REQUIRE(session.advance_to(0.1));
    REQUIRE(evaluations == 7);

    auto checkpoint = session.checkpoint();
    REQUIRE(session.advance_to(0.15));
    REQUIRE(evaluations == 10);

    session.restore(checkpoint);
    REQUIRE(session.advance_to(0.15));
    CHECK(evaluations == 13);
}

TEST_CASE("RK - dense output construction is deferred", "[rk][dense][refactor]")
{
    int evaluations = 0;
    auto prob = ode::make_problem([&evaluations](double, double y) {
        ++evaluations;
        return -y;
    }, 0.0, 1.0);

    using Stepper = ode::Dop853Stepper<decltype(prob)>;
    Stepper stepper;
    auto result = stepper.step_deferred(prob, 0.0, 1.0, 0.01);
    REQUIRE(std::isfinite(result.y));
    CHECK(evaluations == 12);

    auto dense = stepper.make_dense(prob, 0.0, 1.0, result.y, 0.01);
    CHECK(evaluations == 16);
    CHECK(std::isfinite(dense(0.005)));
    CHECK(evaluations == 16);
}
