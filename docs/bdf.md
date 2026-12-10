# BDF

Available only with ODE_WITH_EIGEN enabled (Conan with_eigen). Use solve_ivp(problem, BDF{}, options) or BDFDense for linear interpolation at requested epochs. The existing Radau state codec and error norm are reused. Analytic Jacobians can be supplied through the existing with_radau_jacobian adapter; otherwise forward differences are used.

Variable-step BDF2 with backward Euler startup and fallback when step ratios leave [0.2,2]. Simplified Newton solves the implicit residual; BDF1 comparison estimates error conservatively with an order-two controller. History advances only on a subsequent call at the accepted endpoint. Orders 3–5 and higher-order error estimators are not implemented.

Dense output is linear, not a high-order continuous extension. No cross-step Jacobian reuse or sparse solver. Regression tests are supplied but C++ execution and convergence studies remain pending.
