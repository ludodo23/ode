# Implicit solver and Jacobian contracts

## Optional Eigen architecture

The explicit Runge–Kutta and symplectic cores do not require Eigen. Implicit steppers are declared only when Eigen is enabled:

- CMake: `-DODE_WITH_EIGEN=ON`;
- Conan: `-o with_eigen=True`;
- consumers receive the propagated `ODE_WITH_EIGEN=1` definition.

CI validates both the default dependency-free configuration and the Eigen configuration.

## Jacobian providers

Use `ode::with_jacobian(problem, callback)` to provide an analytic Jacobian to BDF or Radau IIA. The callback receives `(t, y)` and returns either a scalar derivative for a scalar state or an Eigen matrix whose rows correspond to RHS components. The older `ode::with_radau_jacobian` adapter remains available for compatibility.

Without an analytic callback, the shared provider uses forward finite differences with perturbation `sqrt(epsilon) * max(1, abs(y[i]))`. Analytic and finite-difference providers have the same dimension and finite-value checks. The analytic adapter is intended for first-order problems; second-order problems use the numerical provider after augmentation.

## Nonlinear and linear contracts

BDF, Radau IIA and Rosenbrock own their matrices, LU factorizations, and reusable work vectors. Factorizations are reused during the nonlinear iterations of an attempted step; they are not shared globally or retained as a cross-step Jacobian cache. Intermediate vectors are reused across attempts and copied with checkpoints as described in [Reusable integration workspace](workspace.md).

The simplified Newton contracts are:

- BDF: at most 20 iterations;
- Radau IIA: at most 16 iterations;
- a singular or non-finite linear factorization is a non-retryable failure;
- nonlinear non-convergence is retryable, so the adaptive controller may reduce the step.

`WeightedMaxError` carries the diagnostics `failure`, `retryable`, and `iterations`. On success, `failure` is null. On failure, `solve_ivp`, `integrate`, and persistent sessions return `success=false` with the corresponding message instead of throwing for expected input, Jacobian, factorization, or nonlinear failures.

Diagnostics include:

- `Invalid implicit input`;
- `RHS dimension mismatch` and `Non-finite RHS`;
- `Jacobian dimension mismatch`, `Scalar Jacobian dimension mismatch`, and `Non-finite Jacobian`;
- `Singular linear factorization`;
- `Non-finite residual`, `Non-finite linear correction`, and `Non-finite state`;
- `Nonlinear iteration did not converge`;
- `Non-finite error estimate` and the fallback `Implicit solve failed`.

## Numerical assumptions

These are dense reference implementations, not sparse or large-scale solvers. Jacobian and factorization data are refreshed for each attempted step. Finite differences inherit the usual truncation and roundoff limitations. Nonlinear convergence and linear solvability depend on the problem, state, and step size.

## Verification

`tests/test_implicit_interfaces.cpp` covers the shared analytic provider, dimension mismatches, non-finite Jacobians, singular factorizations, and retryable nonlinear non-convergence. Existing BDF and Radau IIA tests cover analytical solutions, stiff systems, dense output, backward integration, and checkpoint history. CI defines jobs for both dependency configurations.
