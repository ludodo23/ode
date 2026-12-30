# Rosenbrock

Rosenbrock integration is available only when `ODE_WITH_EIGEN` is enabled, including Conan builds with `with_eigen=True`. Use `solve_ivp(problem, Rosenbrock{}, options)` or `RosenbrockDense` for linear interpolation at requested epochs.

## Method

The stepper implements a two-stage, L-stable ROS2 method of order 2(1), with `gamma = 1 - 1/sqrt(2)`. For `J = df/dy` and `ft = df/dt`, the stages are

```text
k1 = (I - gamma*h*J)^-1 (h*f(t,y) + gamma*h^2*ft)
k2 = (I - gamma*h*J)^-1 (h*f(t+h,y+k1) - 2*gamma*h*J*k1 - gamma*h^2*ft)
y_new = y + (k1 + k2)/2
```

The embedded estimate is `(k2 - k1)/2`. One LU factorization is computed per step and reused for both stages. There is no cross-step Jacobian or factorization reuse, and no sparse solver.

The nonautonomous derivative is approximated by a forward difference with a perturbation in the integration direction. Signed time steps, including backward integration, are supported.

## Eigen contracts and diagnostics

The implementation reuses the shared Eigen state codec, Jacobian provider, and weighted maximum error norm. Analytic Jacobians can be supplied with `with_jacobian` or `with_radau_jacobian`; otherwise forward differences are used. Dimension mismatches, non-finite RHS/Jacobian values, invalid inputs, and singular factorizations produce explicit diagnostics. Singular factorizations are nonretryable; ordinary error rejections are handled by the adaptive controller.

Dense output is linear interpolation, not a high-order continuous extension.

## Verification

`tests/test_rosenbrock.cpp` covers stiff nonautonomous relaxation, Robertson kinetics, second-order convergence, analytic Jacobian reuse, Jacobian dimension diagnostics, singular factorization, dense output, backward integration, rejected-step reduction, and non-finite RHS handling. The complete Eigen test suite passes with 122 tests.
