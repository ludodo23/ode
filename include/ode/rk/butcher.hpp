#pragma once

#include <cstddef>

namespace ode {

template<typename Derived, std::size_t Stages>
class ButcherTableau {
public:
    static constexpr std::size_t stage_count = Stages;

    static constexpr const auto& c_values() { return Derived::c; }
    static constexpr const auto& a_values() { return Derived::a; }

    static constexpr const auto& b_values()
        requires requires { Derived::b; }
    {
        return Derived::b;
    }

    static constexpr const auto& b_high_values()
        requires requires { Derived::b_high; }
    {
        return Derived::b_high;
    }

    static constexpr const auto& b_low_values()
        requires requires { Derived::b_low; }
    {
        return Derived::b_low;
    }
};

}
