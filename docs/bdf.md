# BDF

Available only with `ODE_WITH_EIGEN` enabled (Conan `with_eigen`). Use `solve_ivp(problem, BDF{}, options)` or `BDFDense` for linear interpolation at requested epochs. The shared Eigen state codec, error norm, Jacobian provider, and failure diagnostics are documented in [Implicit solver and Jacobian contracts](implicit_solvers.md).

Variable-step BDF2 with backward Euler startup and fallback when step ratios leave `[0.2,2]`. Simplified Newton solves the implicit residual with at most 20 iterations. BDF1 comparison estimates error conservatively with an order-two controller. History advances only on a subsequent call at the accepted endpoint. Orders 3–5 and higher-order error estimators are not implemented.

An analytic Jacobian can be supplied with `ode::with_jacobian` for first-order problems; without one, the shared provider uses forward finite differences. The legacy `ode::with_radau_jacobian` adapter remains available.

Dense output is linear, not a high-order continuous extension. Workspace is owned by the stepper. There is no cross-step Jacobian reuse or sparse solver. Regression tests cover stiff scalar and vector systems, analytic and numerical Jacobians, failure diagnostics, backward integration, and session checkpoints.
