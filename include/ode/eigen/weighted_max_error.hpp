#pragma once

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>

namespace ode::eigen {

struct WeightedMaxError {
    Eigen::VectorXd delta,scale;
    bool valid;
    const char* failure = nullptr;
    bool retryable = false;
    int iterations = 0;

    double operator()(double atol,double rtol) const {
        if(!valid) return std::numeric_limits<double>::infinity();
        double e=0;
        for(Eigen::Index i=0;i<delta.size();++i) {
            double d=atol+rtol*scale[i];
            if(!std::isfinite(d) || d<=0) return std::numeric_limits<double>::infinity();
            e=std::max(e,std::abs(delta[i])/d);
        }
        return e;
    }
};

} // namespace ode::eigen
#endif // ODE_WITH_EIGEN