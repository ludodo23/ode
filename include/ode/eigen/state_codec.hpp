#pragma once

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include "ode/states.hpp"
#include <Eigen/Core>

namespace ode::eigen {

struct StateCodec {
    template<class S>
    static void pack_into(const S& y, Eigen::VectorXd& v) {
        v.resize(state_size(y));
        for (Eigen::Index i=0;i<v.size();++i) v[i]=state_at(y,i);
    }

    template<class S>
    static Eigen::VectorXd pack(const S& y) {
        Eigen::VectorXd v;
        pack_into(y,v);
        return v;
    }

    template<class S>
    static S unpack(const Eigen::VectorXd& v,const S& prototype) {
        if constexpr (ScalarState<S>) return static_cast<S>(v[0]);
        else if constexpr (is_augmented_v<S>) {
            auto n=state_size(prototype.y);
            return S{unpack(v.head(n),prototype.y),unpack(v.tail(v.size()-n),prototype.yp)};
        } else {
            S y=prototype;
            for(Eigen::Index i=0;i<v.size();++i) y[i]=v[i];
            return y;
        }
    }
};

} // namespace ode::eigen
#endif // ODE_WITH_EIGEN