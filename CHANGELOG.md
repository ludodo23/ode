# Changelog

## 0.8.0

### Added
- Add a fourth-order Yoshida symplectic integrator with optimized composition and regression tests (#9).

### Tests
- Add Yoshida composition, convergence, invariant, backward, session, and Eigen regressions (#9).

## 0.7.0

### Added
- Add reusable integration workspaces with allocation reuse for RK, BDF, Radau IIA and Rosenbrock steppers (#35).
- Add a configurable PI step controller with optional integral control and validation (#36).

### Changed
- Organize generic RK infrastructure under `ode::stepper` and remove redundant `rk/` and `symplectic/` umbrella headers (#35).

### Tests
- Add workspace, allocation, checkpoint, and PI controller regressions (#35, #36).

## 0.6.0

### Added
- Add variable-step BDF orders 3–5 with order-aware adaptive error control and multistep history preservation (#4).

### Tests
- Add manufactured exact-history, variable-step fallback, backward, and rejected-step BDF regressions (#4).

## 0.5.0

### Added
- Add adaptive ROS2 Rosenbrock integration with optional Eigen Jacobian providers (#5).

### Tests
- Add stiff, convergence, Jacobian, dense-output, backward, rejection, and failure regressions for Rosenbrock (#5).

## 0.4.0

### Added
- Add variational parameter sensitivity integration (#26).

### Changed
- Refactor generic Runge-Kutta steppers with shared Butcher tableaux, reusable workspaces, deferred dense output, and accepted-step FSAL reuse (#7).

### Tests
- Add Butcher consistency, FSAL reuse/invalidation, and deferred dense-output regressions (#7).

## 0.3.0

### Added
- Define shared analytic and finite-difference Jacobian providers and implicit solver failure contracts (#25).

### Changed
- Run CI workflows only after merged PRs targeting `main` (#55).

### Tests
- Add long-term Velocity-Verlet invariant regressions (#24).
- Add implicit Jacobian and failure-contract regressions and validate both dependency configurations (#25).

## 0.2.0

### Added
- Backward time integration, descending `t_eval`, and signed adaptive controllers (#29).
- Event detection with direction filtering, terminal events, simultaneous roots, and augmented states (#23).
- Persistent integration sessions with successive deadlines, checkpoints, restoration, and reset semantics (#43).

### Fixed
- Validate integration options, sampling epochs, and non-finite states (#30, #31).
- Reject incompatible problems for symplectic steppers (#32).

### Tests
- Cover adaptive rejection termination, incomplete integration reporting, and adaptive error and dense-output behavior (#22, #27, #28).
