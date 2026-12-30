# BDF

Available only with `ODE_WITH_EIGEN` enabled (Conan `with_eigen`). Use `solve_ivp(problem, BDF{}, options)` or `BDFDense` for linear interpolation at requested epochs. The shared Eigen state codec, error norm, Jacobian provider, and failure diagnostics are documented in [Implicit solver and Jacobian contracts](implicit_solvers.md).

BDF orders 1–5 are implemented. The first steps use the highest order supported by the accepted history: backward Euler startup, then BDF2, and so on. Variable-step coefficients are computed from Lagrange interpolation at the new epoch and the previous accepted epochs. The highest admissible order is selected while adjacent step ratios remain in `[0.2,2]`; otherwise the order is reduced, down to BDF1.

For order one, the error estimate uses two half steps. For orders two through five, it compares the selected method with the next lower order, and the adaptive controller uses the corresponding error order. As with other multistep methods, the lower-order startup can limit global accuracy until enough history has been accepted. Orders 4 and 5 also inherit the usual BDF stability restrictions; the step-ratio safeguard is not a substitute for problem-specific stiffness analysis.

An analytic Jacobian can be supplied with `ode::with_jacobian` for first-order problems; without one, the shared provider uses forward finite differences. The legacy `ode::with_radau_jacobian` adapter remains available.

Dense output is linear, not a high-order continuous extension. Simplified Newton solves each implicit residual with at most 20 iterations. Accepted steps commit their starting state to the multistep history; rejected attempts leave that history unchanged. Checkpoints copy the stepper, including its history, so replaying a session follows the same numerical path. Workspace is owned by the stepper. There is no cross-step Jacobian reuse or sparse solver. Regression tests cover manufactured exact-history polynomials in both integration directions, variable-step fallback, rejected attempts, stiff scalar and vector systems, analytic and numerical Jacobians, failure diagnostics, backward integration, and session checkpoints.
