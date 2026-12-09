#pragma once

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include "ode/step_result.hpp"
#include "ode/states.hpp"
#include <Eigen/Dense>
#include <array>
#include <algorithm>
#include <utility>
#include <type_traits>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ode {
// Three-stage Radau IIA, order five. Simplified Newton with reusable dense factorization.
template<class Problem>
struct RadauIIAStepper {
    using State = typename Problem::state_type;
    using Vec = Eigen::VectorXd;
    static constexpr double s = 2.4494897427831780982;
    static constexpr double c[3] = {(4-s)/10,(4+s)/10,1};
    static constexpr double a[3][3] = {
        {(88-7*s)/360,(296-169*s)/1800,(-2+3*s)/225},
        {(296+169*s)/1800,(88+7*s)/360,(-2-3*s)/225},
        {(16-s)/36,(16+s)/36,1./9}
    };
    static Vec pack(const State& y) {
        Vec v(state_size(y));
        for (Eigen::Index i=0;i<v.size();++i) v[i]=state_at(y,i);
        return v;
    }
    template<class S>
    static S unpack(const Vec& v,const S& prototype) {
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
    struct Segment {
        double t,h;
        State y;
        std::array<State,3> k;
        State operator()(double time) const {
            double x=(time-t)/h;
            State out=y;
            for(int i=0;i<3;++i) {
                int j=(i+1)%3,l=(i+2)%3;
                double w=(x*x*x/3-(c[j]+c[l])*x*x/2+c[j]*c[l]*x)
                    /((c[i]-c[j])*(c[i]-c[l]));
                out=out+(h*w)*k[i];
            }
            return out;
        }
    };
    struct Dense {
        Segment segment;
        State operator()(double t) const { return segment(t); }
    };
    struct Error {
        Vec delta,scale;
        bool valid;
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
    // Workspace belongs to the stepper, never to the problem or a global cache.
    Eigen::MatrixXd matrix,jac,error_matrix;
    Eigen::FullPivLU<Eigen::MatrixXd> lu,error_lu;
    Vec z,residual,stage_rhs;

    auto step(const Problem& p,double t,const State& y,double h) {
        Segment seg{t,h,y,{y,y,y}};
        Vec base=pack(y);
        const Eigen::Index n=base.size();
        auto failure=[&]() {
            return AdaptiveStepResult<State,Dense,Error>{
                y,{Vec::Zero(n),base.cwiseAbs(),false},{seg}};
        };
        if(n==0 || !base.allFinite() || !std::isfinite(h) || h<=0) return failure();
        auto rhs=[&](double time,const Vec& v)->Vec {
            Vec f=pack(p.f(time,unpack(v,y)));
            if(f.size()!=n) throw std::invalid_argument("Radau IIA RHS dimension mismatch");
            return f;
        };
        Vec f0=rhs(t,base);
        if(!f0.allFinite()) return failure();
        jac.resize(n,n);
        if constexpr (requires { p.jacobian(t,y); }) {
            auto j=p.jacobian(t,y);
            if constexpr (std::is_convertible_v<decltype(j),double>) {
                if(n!=1) throw std::invalid_argument("Scalar Jacobian requires scalar state");
                jac(0,0)=j;
            } else {
                if(j.rows()!=n || j.cols()!=n)
                    throw std::invalid_argument("Radau IIA Jacobian dimension mismatch");
                jac=j;
            }
        } else {
            for(Eigen::Index l=0;l<n;++l) {
                Vec perturbed=base;
                double eps=std::sqrt(std::numeric_limits<double>::epsilon())*
                    std::max(1.,std::abs(base[l]));
                perturbed[l]+=eps;
                jac.col(l)=(rhs(t,perturbed)-f0)/(perturbed[l]-base[l]);
            }
        }
        if(!jac.allFinite()) return failure();
        matrix.setIdentity(3*n,3*n);
        for(int i=0;i<3;++i)
            for(int j=0;j<3;++j)
                matrix.block(i*n,j*n,n,n)-=h*a[i][j]*jac;
        lu.compute(matrix);
        if(!lu.isInvertible()) return failure();
        z.setZero(3*n);
        residual.resize(3*n);
        stage_rhs.resize(3*n);
        bool converged=false;
        for(int iter=0;iter<16;++iter) {
            for(int j=0;j<3;++j)
                stage_rhs.segment(j*n,n)=rhs(t+c[j]*h,base+z.segment(j*n,n));
            for(int i=0;i<3;++i) {
                Vec sum=Vec::Zero(n);
                for(int j=0;j<3;++j)
                    sum+=a[i][j]*stage_rhs.segment(j*n,n);
                residual.segment(i*n,n)=z.segment(i*n,n)-h*sum;
            }
            if(!residual.allFinite()) return failure();
            Vec correction=lu.solve(residual);
            if(!correction.allFinite()) return failure();
            z-=correction;
            if(correction.lpNorm<Eigen::Infinity>()<=1e-12*(1+z.lpNorm<Eigen::Infinity>())) {
                converged=true;
                break;
            }
        }
        if(!converged) return failure();
        for(int i=0;i<3;++i)
            seg.k[i]=unpack(rhs(t+c[i]*h,base+z.segment(i*n,n)),y);
        Vec end=base+z.tail(n);
        // Third-order embedded Radau estimator, filtered by the real
        // eigenvalue of A^{-1}; the error scales as h^4.
        constexpr double mu=3.637834252744496;
        Vec defect=f0+(((-13-7*s)/3)*z.segment(0,n)
                     +((-13+7*s)/3)*z.segment(n,n)
                     -z.segment(2*n,n)/3)/h;
        error_matrix=-jac;
        error_matrix.diagonal().array()+=mu/h;
        error_lu.compute(error_matrix);
        if(!error_lu.isInvertible()) return failure();
        Vec delta=error_lu.solve(defect);
        if(!delta.allFinite() || !end.allFinite()) return failure();
        return AdaptiveStepResult<State,Dense,Error>{
            unpack(end,y),{delta,base.cwiseAbs().cwiseMax(end.cwiseAbs()),true},{seg}};
    }
};

// Optional analytic Jacobian for first-order problems. The callback returns
// a scalar derivative or an Eigen matrix of df/dy, with rows = RHS components.
template<class Problem,class Jacobian>
struct RadauJacobianProblem : Problem {
    Jacobian jacobian;
};

template<class Problem,class Jacobian>
auto with_radau_jacobian(Problem problem,Jacobian jacobian) {
    return RadauJacobianProblem<Problem,Jacobian>{std::move(problem),std::move(jacobian)};
}
} // namespace ode

#endif // ODE_WITH_EIGEN
