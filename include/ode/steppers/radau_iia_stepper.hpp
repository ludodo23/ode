#pragma once

#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include "ode/step_result.hpp"
#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ode {
// Three-stage Radau IIA, order five. Dense Newton solve with numerical Jacobian.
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
    static State unpack(const Vec& v,const State& prototype) {
        if constexpr (ScalarState<State>) return static_cast<State>(v[0]);
        else {
            State y=prototype;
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
        Segment left,right;
        State operator()(double t) const {
            return t<=right.t ? left(t):right(t);
        }
    };
    struct Error {
        Vec delta,scale;
        bool valid;
        double operator()(double atol,double rtol) const {
            if(!valid) return std::numeric_limits<double>::infinity();
            double e=0;
            for(Eigen::Index i=0;i<delta.size();++i) {
                double d=atol+rtol*scale[i];
                if(d<=0) return std::numeric_limits<double>::infinity();
                e=std::max(e,std::abs(delta[i])/d);
            }
            return e;
        }
    };
    bool collocate(const Problem& p,double t,const State& y,double h,Segment& seg,State& end) const {
        const Vec base=pack(y);
        const Eigen::Index n=base.size();
        if(n==0 || !base.allFinite()) return false;
        Vec k(3*n);
        auto rhs=[&](double time,const Vec& v)->Vec {
            Vec f=pack(p.f(time,unpack(v,y)));
            if(f.size()!=n) throw std::invalid_argument("Radau IIA RHS dimension mismatch");
            return f;
        };
        Vec initial=rhs(t,base);
        for(int i=0;i<3;++i) k.segment(i*n,n)=initial;
        for(int iter=0;iter<12;++iter) {
            Vec residual(3*n);
            Eigen::MatrixXd matrix=Eigen::MatrixXd::Identity(3*n,3*n);
            for(int i=0;i<3;++i) {
                Vec stage=base;
                for(int j=0;j<3;++j) stage+=h*a[i][j]*k.segment(j*n,n);
                Vec f=rhs(t+c[i]*h,stage);
                if(!f.allFinite()) return false;
                residual.segment(i*n,n)=k.segment(i*n,n)-f;
                Eigen::MatrixXd jac(n,n);
                for(Eigen::Index l=0;l<n;++l) {
                    Vec perturbed=stage;
                    double eps=std::sqrt(std::numeric_limits<double>::epsilon())*std::max(1.,std::abs(stage[l]));
                    perturbed[l]+=eps;
                    jac.col(l)=(rhs(t+c[i]*h,perturbed)-f)/(perturbed[l]-stage[l]);
                }
                for(int j=0;j<3;++j) matrix.block(i*n,j*n,n,n)-=h*a[i][j]*jac;
            }
            if(!matrix.allFinite() || !residual.allFinite()) return false;
            Eigen::FullPivLU<Eigen::MatrixXd> lu(matrix);
            if(!lu.isInvertible()) return false;
            Vec correction=lu.solve(residual);
            if(!correction.allFinite()) return false;
            k-=correction;
            if(correction.lpNorm<Eigen::Infinity>()<=1e-11*(1+k.lpNorm<Eigen::Infinity>())) {
                for(int i=0;i<3;++i) seg.k[i]=unpack(k.segment(i*n,n),y);
                end=seg(t+h);
                return pack(end).allFinite();
            }
        }
        return false;
    }
    auto step(const Problem& p,double t,const State& y,double h) const {
        Segment full{t,h,y,{y,y,y}},left{t,h/2,y,{y,y,y}},right{t+h/2,h/2,y,{y,y,y}};
        State coarse=y,mid=y,fine=y;
        bool ok=collocate(p,t,y,h,full,coarse) && collocate(p,t,y,h/2,left,mid);
        right.y=mid;
        ok=ok && collocate(p,t+h/2,mid,h/2,right,fine);
        Vec v=pack(fine),u=pack(y);
        Error error{(v-pack(coarse))/31.,u.cwiseAbs().cwiseMax(v.cwiseAbs()),ok};
        return AdaptiveStepResult<State,Dense,Error>{fine,error,{left,right}};
    }
};
} // namespace ode

#endif // ODE_WITH_EIGEN
