# Persistent integration sessions

## Advancing to deadlines

`make_integrator` creates a session that owns the problem, stepper, and controller:

```cpp
auto problem = ode::make_problem([](double, double y) { return -y; }, 0.0, 1.0);
ode::Options options;
options.dt = 0.05;
options.rtol = 1e-8;
options.atol = 1e-10;

auto session = ode::make_integrator(problem, ode::RK45{}, options);
session.advance_to(0.3);
session.advance_to(0.75);

double t = session.time();
double y = session.state();
```

`advance_to` returns `true` on success. It clamps the last step to the requested deadline and does not accumulate a trajectory. A repeated deadline is a successful no-op. The sign of `options.dt` fixes the integration direction; a target requiring the opposite direction is rejected. Use a new session to reverse direction.

The session exposes the last accepted `time()` and `state()`, the proposed `next_step()`, `success()`, `message()`, and the per-call `n_steps()` and `n_rejected()` counters. `options.max_steps` applies to each `advance_to` call. `options.t_end` and `options.t_eval` are not used by the session API.

For second-order and separable problems, `state()` is an `AugmentedState<S>` containing both position and velocity.

## Checkpoints and restoration

`checkpoint()` returns a copied checkpoint containing the problem, callback, stepper, controller, accepted state, diagnostics, and numerical history. `restore()` restores all of them, so replaying the same deadline reproduces the same numerical path, including adaptive controller history and BDF multistep history.

A checkpoint is tied to the session's C++ types. It owns its data and does not borrow the original problem or callback. The problem and callback must therefore be copyable. A callback that captures external references must keep those references alive for the session and checkpoint lifetime.

## Resetting after a discontinuity

Use `reset(t, state)` to restart at a new accepted state, or `reset(problem)` to replace the problem and its inputs. The replacement problem must have the same C++ type as the session's original problem type.

Both reset forms recreate the stepper and controller and reset the step counters. This invalidates stale derivative caches and multistep history instead of treating a discrete change as an exact checkpoint restoration. The controller restarts from `options.dt` with the session direction.

## Verification

`tests/test_session.cpp` covers fixed and adaptive integration at irregular deadlines, repeated deadlines, adaptive checkpoint/replay, reset with changed inputs, discontinuous inputs, failure with the last accepted state, backward integration, augmented states, and BDF checkpoint/replay when Eigen is enabled. `tests/test_pi_controller.cpp` also covers PI controller checkpoint/replay.
