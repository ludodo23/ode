#pragma once
#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include "ode/eigen/state_codec.hpp"
#include "ode/eigen/weighted_max_error.hpp"
#include "ode/step_result.hpp"
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ode {
template<class Problem>
struct BDFStepper {
    using State=typename Problem::state_type;
    using Codec=eigen::StateCodec;
    using Vec=Eigen::VectorXd;
    using Error=eigen::WeightedMaxError;
    struct Dense {
        double t,h;
        State y0,y1;
        State operator()(double time) const {
            double x=(time-t)/h;
            return (1-x)*y0+x*y1;
        }
    };
    Eigen::MatrixXd jac,matrix;
    Eigen::FullPivLU<Eigen::MatrixXd> lu;
    static Vec pack(const State& y) {return Codec::pack(y);}
    static State unpack(const Vec& v,const State& y) {return Codec::unpack(v,y);}
    auto step(const Problem& p,double t,const State& y,double h) {
        Vec base=pack(y);
        Eigen::Index n=base.size();
        using Result=AdaptiveStepResult<State,Dense,Error>;
        auto fail=[&](){return Result{y,{Vec::Zero(n),base.cwiseAbs(),false},{t,h,y,y}};};
        if(n==0||!base.allFinite()||!std::isfinite(h)||h<=0) return fail();
        auto rhs=[&](double time,const Vec& v)->Vec {
            Vec f=pack(p.f(time,unpack(v,y)));
            if(f.size()!=n) throw std::invalid_argument("RHS dimension mismatch");
            return f;
        };
        auto derivative=[&](double time,const Vec& v,const Vec& f) {
            jac.resize(n,n);
            if constexpr(requires {p.jacobian(time,unpack(v,y));}) {
                auto j=p.jacobian(time,unpack(v,y));
                if constexpr(std::is_convertible_v<decltype(j),double>) {
                    if(n!=1) throw std::invalid_argument("Scalar Jacobian dimension mismatch");
                    jac(0,0)=j;
                } else {
                    if(j.rows()!=n||j.cols()!=n) throw std::invalid_argument("Jacobian dimension mismatch");
                    jac=j;
                }
            } else {
                for(Eigen::Index i=0;i<n;++i) {
                    Vec q=v;
                    q[i]+=std::sqrt(std::numeric_limits<double>::epsilon())*std::max(1.,std::abs(v[i]));
                    jac.col(i)=(rhs(time,q)-f)/(q[i]-v[i]);
                }
            }
            return jac.allFinite();
        };
        // Variable-step BDF2 with BDF1 startup. History is committed only
        // when the next call arrives at the accepted endpoint.
        if(pending && t==pending_time) {
            previous=pending_base; previous_h=pending_h; history=true;
        } else if(pending && t!=pending_start) history=false;
        pending=false;
        if(history && previous.size()!=n) history=false;
        auto implicit=[&](double time,double dt,const Vec& current,
                          const Vec& older,double old_h,bool second,Vec& out) {
            double r=second?dt/old_h:0.;
            double a=(1+2*r)/(1+r);
            Vec target=(1+r)*current;
            if(second) target-=r*r/(1+r)*older;
            out=current;
            Vec f=rhs(time,out);
            if(!f.allFinite()||!derivative(time,out,f)) return false;
            matrix=-dt*jac;
            matrix.diagonal().array()+=a;
            lu.compute(matrix);
            if(!lu.isInvertible()) return false;
            for(int i=0;i<20;++i) {
                Vec residual=a*out-target-dt*rhs(time,out);
                if(!residual.allFinite()) return false;
                Vec correction=lu.solve(residual);
                if(!correction.allFinite()) return false;
                out-=correction;
                if(correction.lpNorm<Eigen::Infinity>()<=1e-12*(1+out.lpNorm<Eigen::Infinity>())) return out.allFinite();
            }
            return false;
        };
        bool second=history && h/previous_h<=2. && h/previous_h>=0.2;
        Vec full,half,end;
        if(!implicit(t+h,h,base,previous,previous_h,second,full)) return fail();
        Vec delta;
        if(second) {
            // Conservative embedded BDF1 comparison, O(h^2).
            if(!implicit(t+h,h,base,previous,previous_h,false,end)) return fail();
            delta=full-end;
        } else {
            if(!implicit(t+h/2,h/2,base,previous,previous_h,false,half) ||
               !implicit(t+h,h/2,half,base,h/2,false,end)) return fail();
            delta=2*(end-full);
        }
        if(!delta.allFinite()) return fail();
        pending=true; pending_time=t+h; pending_start=t;
        pending_base=base; pending_h=h;
        State out=unpack(full,y);
        return Result{out,{delta,base.cwiseAbs().cwiseMax(full.cwiseAbs()),true},{t,h,y,out}};
    }
private:
    bool history=false,pending=false;
    double previous_h=0,pending_h=0,pending_time=0,pending_start=0;
    Vec previous,pending_base;
};
} // namespace ode
#endif
