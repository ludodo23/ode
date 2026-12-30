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

## Numerical audit

Velocity Verlet is a second-order symplectic method for separable Hamiltonian systems with acceleration depending only on position. It does not conserve energy or phase exactly. For stable step sizes, the energy can remain in a bounded band without secular drift, while phase error may accumulate over long integrations.

The audit covered the following cases:

- Harmonic oscillator: 1,000,000 steps with `dt=0.01`; maximum absolute energy drift was approximately `1.25e-5`, and the position amplitude remained bounded.
- Kepler circular orbit: 1,000,000 steps with `dt=0.001`; maximum absolute energy drift was approximately `1.87e-13` and maximum absolute angular-momentum drift was approximately `6.29e-14`. The radius had a bounded oscillation of approximately `5.0e-7`; it is not exactly constant.
- Quartic oscillator with potential `V(x)=x^4/4`: 100,000 steps with `dt=0.001`; maximum absolute energy drift was approximately `8.34e-8`.
- Forward/backward round trip from a nonzero initial time: position and velocity errors were approximately `1.33e-15` and `3.64e-17`, respectively.

These are numerical observations, not exact invariants. Large steps, close approaches, time- or velocity-dependent acceleration, and non-finite values are outside the assumptions and can cause instability or explicit failure. No production code change was required by this audit; `tests/test_symplectic.cpp` now covers long-term energy bounds, Kepler angular momentum, a nonlinear potential, time reversal, and non-finite acceleration.
