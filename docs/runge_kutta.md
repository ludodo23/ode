# Runge–Kutta architecture

The explicit and embedded Runge–Kutta steppers share the same stage-computation path. Method coefficients remain in their Butcher tableau providers, while `ode::ButcherTableau` provides the common compile-time interface (`stage_count`, `c_values`, `a_values`, and the applicable weight accessors).

`ode::stepper::RKWorkspace` owns the stage derivatives, stage states and reusable result/high-order accumulators. Both `ExplicitRKStepper` and `EmbeddedRKStepper` reuse this workspace instead of allocating a new stage array for every call. See [Reusable integration workspace](workspace.md) for the allocation benchmark and ownership details.

## Dense output after acceptance

`EmbeddedRKStepper::step()` retains its eager behavior for direct callers. Integration uses `step_deferred()` instead: the step computes the accepted candidate and error estimate first, and `make_dense()` constructs the method-specific dense output only after the controller accepts the step. Rejected steps therefore do not perform dense-output-only function evaluations, especially the additional DOP853 stages.

The existing `AdaptiveStepResult` and method-specific dense output types remain unchanged. `integrate()` and `IntegratorSession` use the deferred path when it is available.

## FSAL reuse

For FSAL tableaux, the derivative at the accepted high-order endpoint can be reused as the first stage of the next step. `accept()` publishes that derivative; `reject()` invalidates it. A rejected or reduced step never reuses the derivative from its unaccepted endpoint. Resetting a session creates a fresh stepper workspace, while checkpoint and restore preserve it.

`tests/test_rk_refactor.cpp` covers Butcher row consistency, generic explicit stepping, accepted-step FSAL reuse, rejection invalidation, deferred DOP853 dense construction, and FSAL workspace restoration in sessions. The existing fixed-step, adaptive, dense-output, event, backward-integration, session, and variational suites provide regression coverage.
