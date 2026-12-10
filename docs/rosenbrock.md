# Rosenbrock

Available only with ODE_WITH_EIGEN enabled (Conan with_eigen). Use solve_ivp(problem, Rosenbrock{}, options) or RosenbrockDense for linear interpolation at requested epochs. The existing Radau state codec and error norm are reused. Analytic Jacobians can be supplied through the existing with_radau_jacobian adapter; otherwise forward differences are used.

Two-stage L-stable ROS2, gamma = 1 - 1/sqrt(2), second-order solution with first-order embedded estimate. A single factorization is reused for both stages. The nonautonomous time derivative is approximated by forward differences.

Dense output is linear, not a high-order continuous extension. No cross-step Jacobian reuse or sparse solver. Regression tests are supplied but C++ execution and convergence studies remain pending.
