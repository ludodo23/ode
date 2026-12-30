# Rosenbrock

Rosenbrock integration is available only when `ODE_WITH_EIGEN` is enabled, including Conan builds with `with_eigen=True`. Use `solve_ivp(problem, Rosenbrock{}, options)` or `RosenbrockDense` for linear interpolation at requested epochs.

## Method

The stepper implements a two-stage, L-stable ROS2 method of order 2(1), with
$$
\gamma=1-\frac{1}{\sqrt{2}},\qquad J=\frac{\partial f}{\partial y},\qquad
f_t=\frac{\partial f}{\partial t}.
$$
For a step $h$, the stages and update are
$$
\begin{aligned}
k_1&=(I-\gamma hJ)^{-1}\left(hf(t,y)+\gamma h^2f_t\right),\\
k_2&=(I-\gamma hJ)^{-1}\left(hf(t+h,y+k_1)-2\gamma hJk_1-\gamma h^2f_t\right),\\
y_{\mathrm{new}}&=y+\frac{k_1+k_2}{2}.
\end{aligned}
$$

The embedded estimate is $\frac{k_2-k_1}{2}$. One LU factorization is computed per step and reused for both stages. There is no cross-step Jacobian or factorization reuse, and no sparse solver.

The nonautonomous derivative is approximated by a forward difference with a perturbation in the integration direction. Signed time steps, including backward integration, are supported.

## Eigen contracts and diagnostics

The implementation reuses the shared Eigen state codec, Jacobian provider, and weighted maximum error norm. Analytic Jacobians can be supplied with `with_jacobian` or `with_radau_jacobian`; otherwise forward differences are used. Dimension mismatches, non-finite RHS/Jacobian values, invalid inputs, and singular factorizations produce explicit diagnostics. Singular factorizations are nonretryable; ordinary error rejections are handled by the adaptive controller.

Dense output is linear interpolation, not a high-order continuous extension.

## Verification

`tests/test_rosenbrock.cpp` covers stiff nonautonomous relaxation, Robertson kinetics, second-order convergence, analytic Jacobian reuse, Jacobian dimension diagnostics, singular factorization, dense output, backward integration, rejected-step reduction, and non-finite RHS handling. The complete Eigen test suite provides regression coverage.
