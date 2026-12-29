# Symplectic integration

## Compatible problems

The `Verlet` method is a symplectic integrator for separable second-order systems:

```text
x'' = a(x),  x(t0) = x0,  x'(t0) = v0
```

Create these systems with `make_separable`. The acceleration must depend only on the position `x`; it must not depend on time or velocity.

First-order `ODEProblem` values and general second-order `SecondOrderODEProblem` values with `f(t, y, y')` are not compatible with symplectic methods.

## Enforcement

`solve_ivp` rejects a symplectic method combined with an incompatible problem type. The returned solution has `success=false` and the message `Symplectic steppers require a separable problem`.

Valid separable problems keep their existing behavior. The lower-level `VelocityVerletStepper` expects the augmented state produced by `make_aug_problem`.
