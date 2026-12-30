# Reusable integration workspace

## Ownership and reuse

`IntegratorSession` owns the problem, stepper and controller across successive deadlines, as described in [Persistent integration sessions](session.md). The stepper-owned workspaces provide the intermediate storage reused by those calls.

The generic RK infrastructure lives in `ode/steppers/` under `ode::stepper`, with `RKWorkspace` in `ode/steppers/workspace.hpp`. The previous `rk/` and `symplectic/` umbrella headers are removed; include `ode/steppers.hpp` for the standard stepper set.

`ode::stepper::RKWorkspace` owns the stage arrays, stage states, FSAL data, and the result and high-order accumulators. `ode::stepper::add_scaled` uses in-place accumulation when the state supports it and recursively handles augmented states. The explicit and embedded RK steppers reuse these accumulators instead of creating a new accumulator for every stage contribution.

For Eigen-based steppers, `ode::eigen::StateCodec::pack_into` fills an existing vector. BDF, Radau IIA and Rosenbrock keep their base, RHS, residual and other work vectors in the stepper and reuse them on subsequent attempts. Jacobians and factorizations are still recomputed according to the [implicit solver contracts](implicit_solvers.md); they are not a cross-step cache.

Checkpoints copy the stepper, including its workspace. Resetting a session creates a fresh stepper and therefore fresh work storage. Returned states, error norms, dense-output objects and user-provided RHS values remain responsible for their own storage, so these paths are not allocation-free.

## Allocation benchmark

The following local benchmark compares the `08dcf43` baseline with the workspace changes. It uses GNU C++20, Eigen 3.4.1, a four-component `Eigen::VectorXd` state with `f(t, y) = -y`, and `dt=0.01`, `rtol=1e-6`, `atol=1e-9`. Allocation calls were counted with the GNU linker option `-Wl,--wrap=malloc`; the counts include library and result storage and are environment-specific, not portable regression thresholds.

| Integration path | Baseline `malloc` calls | Workspace `malloc` calls |
| --- | ---: | ---: |
| RK4 `solve_ivp` | 706 | 607 |
| RK45 `solve_ivp` | 172 | 167 |
| BDF `solve_ivp` | 3587 | 2721 |
| Radau IIA `solve_ivp` | 897 | 685 |
| Rosenbrock `solve_ivp` | 22777 | 18232 |
| RK45 session, first call to `0.5` | 88 | 85 |
| RK45 session, next call to `1.0` | 60 | 57 |
| Rosenbrock session, first call to `0.5` | 11182 | 8905 |
| Rosenbrock session, next call to `1.0` | 11132 | 8855 |

The benchmark demonstrates reduced temporary storage, not a guarantee of zero allocations. The numerical regression suites remain the acceptance check for the optimized paths.
