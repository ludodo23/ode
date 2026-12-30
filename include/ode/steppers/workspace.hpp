#pragma once

#include <array>
#include <cstddef>

#include "ode/states.hpp"

namespace ode::stepper {

template<StateType State, std::size_t Stages>
class RKWorkspace {
public:
    using stage_array = std::array<State, Stages>;

    RKWorkspace() = default;

    stage_array& stages() noexcept { return stages_; }
    const stage_array& stages() const noexcept { return stages_; }

    stage_array& stage_states() noexcept { return stage_states_; }
    const stage_array& stage_states() const noexcept { return stage_states_; }

    State& result() noexcept { return result_; }
    const State& result() const noexcept { return result_; }

    State& high_order() noexcept { return high_order_; }
    const State& high_order() const noexcept { return high_order_; }

    State& fsal() noexcept { return fsal_; }
    const State& fsal() const noexcept { return fsal_; }

    State& reused_fsal() noexcept { return reused_fsal_; }
    const State& reused_fsal() const noexcept { return reused_fsal_; }

    bool& fsal_ready() noexcept { return fsal_ready_; }
    bool fsal_ready() const noexcept { return fsal_ready_; }

    bool& candidate_valid() noexcept { return candidate_valid_; }
    bool candidate_valid() const noexcept { return candidate_valid_; }

private:
    stage_array stages_{};
    stage_array stage_states_{};
    State result_{};
    State high_order_{};
    State fsal_{};
    State reused_fsal_{};
    bool fsal_ready_ = false;
    bool candidate_valid_ = false;
};

template<typename State>
void add_scaled(State& target, double scale, const State& value)
{
    if constexpr (is_augmented_v<State>) {
        add_scaled(target.y, scale, value.y);
        add_scaled(target.yp, scale, value.yp);
    } else if constexpr (requires { target += scale * value; }) {
        target += scale * value;
    } else {
        target = target + scale * value;
    }
}

template<typename Tableau>
constexpr const auto& tableau_c()
{
    if constexpr (requires { Tableau::c_values(); }) {
        return Tableau::c_values();
    } else {
        return Tableau::c;
    }
}

template<typename Tableau>
constexpr const auto& tableau_a()
{
    if constexpr (requires { Tableau::a_values(); }) {
        return Tableau::a_values();
    } else {
        return Tableau::a;
    }
}

template<typename Tableau>
constexpr const auto& tableau_b()
{
    if constexpr (requires { Tableau::b_values(); }) {
        return Tableau::b_values();
    } else {
        return Tableau::b;
    }
}

template<typename Tableau>
constexpr const auto& tableau_b_high()
{
    if constexpr (requires { Tableau::b_high_values(); }) {
        return Tableau::b_high_values();
    } else {
        return Tableau::b_high;
    }
}

template<typename Problem, typename Tableau, StateType State, std::size_t Stages>
void compute_stages(const Problem& prob,
                    double t,
                    const State& y,
                    double dt,
                    RKWorkspace<State, Stages>& workspace,
                    std::size_t first_stage = 0)
{
    auto& k = workspace.stages();
    auto& stage_states = workspace.stage_states();
    const auto& c = tableau_c<Tableau>();
    const auto& a = tableau_a<Tableau>();

    for (std::size_t i = first_stage; i < Stages; ++i) {
        auto& yi = stage_states[i];
        yi = y;
        for (std::size_t j = 0; j < i; ++j) {
            add_scaled(yi, dt * a[i][j], k[j]);
        }
        k[i] = prob.f(t + c[i] * dt, yi);
    }
}

}
