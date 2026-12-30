# Symplectic integration

## Compatible problems

The `Verlet` and `Yoshida` methods are symplectic integrators for separable second-order systems:

$$
x^{\prime\prime}=a(x),\qquad x(t_0)=x_0,\qquad x^{\prime}(t_0)=v_0.
$$

Create these systems with `make_separable`. The acceleration must depend only on the position `x`; it must not depend on time or velocity.

First-order `ODEProblem` values and general second-order `SecondOrderODEProblem` values with `f(t, y, y')` are not compatible with symplectic methods.

## Enforcement

`solve_ivp` rejects a symplectic method combined with an incompatible problem type. The returned solution has `success=false` and the message `Symplectic steppers require a separable problem`.

Valid separable problems keep their existing behavior. The lower-level `VelocityVerletStepper` and `YoshidaStepper` expect the augmented state produced by `make_aug_problem`.

## Yoshida fourth-order composition

`Yoshida` is a fixed-step, fourth-order symplectic method obtained by the triple-jump composition of a second-order symmetric method. With $c=\sqrt[3]{2}$, the weights are:

$$
w_1=\frac{1}{2-c},\qquad w_0=-\frac{c}{2-c}.
$$

They satisfy $w_0+2w_1=1$ and $w_0^3+2w_1^3=0$. The implementation uses a synchronized kick–drift–kick form equivalent to three `VelocityVerletStepper` substeps, with four calls to `prob.f` per complete step and position/velocity returned at the same endpoint. The middle substep is negative, so large steps can be less stable; this method does not provide an adaptive error estimator.

References: [Yoshida (1990), equations (4.1) and (4.6)](https://aiichironakano.github.io/phys516/Yoshida-symplectic-PLA00.pdf), [EinsteinPy triple-jump implementation](https://github.com/einsteinpy/einsteinpy/blob/HEAD/src/einsteinpy/integrators/fantasy.py), and [three-body C++ Yoshida4 implementation](https://github.com/nanaka5437/three-body/blob/HEAD/src/simulation.cpp).

`tests/test_yoshida.cpp` covers coefficient identities, equivalence with three Verlet steps, fourth-order convergence, harmonic and Kepler invariants, backward integration, incompatible problems, non-finite acceleration, session replay, and Eigen vector states.

## Verlet numerical audit

Velocity Verlet is a second-order symplectic method for separable Hamiltonian systems with acceleration depending only on position. It does not conserve energy or phase exactly. For stable step sizes, the energy can remain in a bounded band without secular drift, while phase error may accumulate over long integrations.

The audit covered the following cases:

- Harmonic oscillator: 1,000,000 steps with `dt=0.01`; maximum absolute energy drift was approximately `1.25e-5`, and the position amplitude remained bounded.
- Kepler circular orbit: 1,000,000 steps with `dt=0.001`; maximum absolute energy drift was approximately `1.87e-13` and maximum absolute angular-momentum drift was approximately `6.29e-14`. The radius had a bounded oscillation of approximately `5.0e-7`; it is not exactly constant.
- Quartic oscillator with potential $V(x)=x^4/4$: 100,000 steps with `dt=0.001`; maximum absolute energy drift was approximately `8.34e-8`.
- Forward/backward round trip from a nonzero initial time: position and velocity errors were approximately `1.33e-15` and `3.64e-17`, respectively.

These are numerical observations, not exact invariants. Large steps, close approaches, time- or velocity-dependent acceleration, and non-finite values are outside the assumptions and can cause instability or explicit failure. No production code change was required for Verlet by this audit; `tests/test_symplectic.cpp` covers long-term energy bounds, Kepler angular momentum, a nonlinear potential, time reversal, and non-finite acceleration.
