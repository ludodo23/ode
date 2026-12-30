# Radau IIA (order 5)

Enable with Conan `-o "ode/*:with_eigen=True"` or CMake `-DODE_WITH_EIGEN=ON`.
Without Eigen the method tags and stepper are not declared.

Use `solve_ivp(problem, RadauIIA{}, options)` or `RadauIIADense{}` for sampling at t_eval.
For a first-order problem, optionally supply an analytic Jacobian:

```cpp
auto p = ode::make_problem([](double, double y) { return -1000*y; }, 0., 1.);
auto q = ode::with_jacobian(p, [](double, double) { return -1000.; });
auto sol = ode::solve_ivp(q, ode::RadauIIA{}, options);
```

Vector Jacobians return an Eigen matrix with rows corresponding to RHS components.
Without a callback, forward finite differences are used. Second-order problems
are reduced to first order and use numerical Jacobians. The shared provider and
failure contracts are documented in [Implicit solver and Jacobian contracts](implicit_solvers.md).
The legacy `ode::with_radau_jacobian` adapter remains available.

The three-stage collocation equations are solved for stage increments with
simplified Newton. The Jacobian at the start of the step forms the block
matrix $I-hA\otimes J$. Its LU factorization is reused for every Newton iteration.
Workspace is owned by the stepper; Jacobians and factorizations are refreshed
on each attempted step. Nonconvergence and nonfinite evaluations reject the step.

The embedded third-order estimator uses the filtered defect
$$
\left(\frac{\mu}{h}I-J\right)^{-1}
\left[f(t,y)+\frac{1}{h}\sum_{i=1}^{3}E_iZ_i\right],
$$
where $\mu$ is the real eigenvalue of $A^{-1}$, and
$$
E=\left(\frac{-13-7\sqrt{6}}{3},\frac{-13+7\sqrt{6}}{3},-\frac{1}{3}\right).
$$
The controller uses exponent $1/4$.
Dense output integrates the Lagrange basis through the three Radau nodes.

This is a dense reference implementation, not a sparse or large-scale solver.
Cross-step Jacobian reuse and specialized real/complex block decomposition
are potential future performance improvements.

Reference: Hairer and Wanner, Solving Ordinary Differential Equations II,
2nd edition, Radau IIA methods and RADAU5 error estimation.
