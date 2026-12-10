#pragma once
#if defined(ODE_WITH_EIGEN) && ODE_WITH_EIGEN
#include "ode/steppers/radau_iia_stepper.hpp"
namespace ode {
template<class Problem>
struct RosenbrockStepper {
    using State=typename Problem::state_type;
    using Codec=RadauIIAStepper<Problem>;
    using Vec=Eigen::VectorXd;
    using Error=typename Codec::Error;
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
        // ROS2: two-stage L-stable Rosenbrock method, order 2(1).
        constexpr double gamma=1.-0.7071067811865475244;
        Vec f=rhs(t,base);
        if(!f.allFinite()||!derivative(t,base,f)) return fail();
        double eps=std::sqrt(std::numeric_limits<double>::epsilon())*std::max(1.,std::abs(t));
        Vec ft=(rhs(t+eps,base)-f)/((t+eps)-t);
        matrix=-gamma*h*jac;
        matrix.diagonal().array()+=1.;
        lu.compute(matrix);
        if(!lu.isInvertible()||!ft.allFinite()) return fail();
        Vec k1=lu.solve(h*f+gamma*h*h*ft);
        Vec k2=lu.solve(h*rhs(t+h,base+k1)-2*gamma*h*jac*k1-gamma*h*h*ft);
        Vec end=base+.5*(k1+k2),delta=.5*(k2-k1);
        if(!end.allFinite()||!delta.allFinite()) return fail();
        State out=unpack(end,y);
        return Result{out,{delta,base.cwiseAbs().cwiseMax(end.cwiseAbs()),true},{t,h,y,out}};
    }
};
} // namespace ode
#endif
