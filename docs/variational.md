# Variational equations and parameter sensitivities

## Mathematical formulation

For a parameter-dependent ODE

\[
\frac{dy}{dt}=f(t,y,p), \qquad y(t_0)=y_0,
\]

the sensitivity to the scalar parameter \(p\) is

\[
s(t)=\frac{\partial y(t)}{\partial p}.
\]

Differentiating the ODE with respect to \(p\) gives the variational equation

\[
\frac{ds}{dt}=f_y(t,y,p)s+f_p(t,y,p),
\]

where \(f_y\) is the Jacobian with respect to the state and \(f_p\) is the partial derivative with respect to the parameter. The initial sensitivity is

\[
s(t_0)=\frac{\partial y_0}{\partial p},
\]

which is zero when the initial state does not depend on the parameter.

The implementation integrates the augmented system \((y,s)\) with the existing steppers.

## API

```cpp
auto problem = ode::make_variational_problem(
    [](double, double y, double p) { return p * y; },
    0.0, 1.0, 2.0, 0.0);

ode::Options options;
options.dt = 0.05;
options.t_end = 1.0;
options.rtol = 1e-8;
options.atol = 1e-10;

auto solution = ode::solve_ivp(problem, ode::RK45{}, options);
double y = solution.y.back();
double sensitivity = solution.yp.back();
```

`make_variational_problem(f, t0, y0, p, sensitivity0)` expects `f(t, y, p)`. The state and sensitivity have the same C++ state type. Following the existing augmented-state sampler convention, `Solution::y` contains the state and `Solution::yp` contains the sensitivity.

The current implementation supports a scalar parameter and vector states. Multiple parameters require separate integrations, one sensitivity per parameter.

## Numerical assumptions

The implementation uses central differences for the two terms in the variational equation:

\[
f_y s \approx
\frac{f(t,y+\varepsilon s,p)-f(t,y-\varepsilon s,p)}{2\varepsilon},
\qquad
f_p \approx
\frac{f(t,y,p+\delta)-f(t,y,p-\delta)}{2\delta}.
\]

The steps scale with `cbrt(machine_epsilon)` and the relevant state or parameter magnitude. This keeps the API independent of user-supplied derivative callbacks, but the usual finite-difference roundoff and truncation limitations apply. The ODE should be smooth, and discontinuities or poorly scaled parameters can degrade the result.

## Verification

`tests/test_variational.cpp` covers:

- scalar analytical sensitivity and comparison with a finite difference of the solution;
- vector-state sensitivities for a parametric harmonic oscillator;
- backward integration;
- adaptive RK45 integration;
- explicit failure for a non-finite parameter.
