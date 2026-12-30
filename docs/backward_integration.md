# Backward integration

## Direction and signed steps

Set `t_end` below the initial time `t0` and use a negative `dt` to integrate backward in time. The sign of `dt` must match the direction from `t0` to `t_end`:

- forward integration: $t_{\mathrm{end}}>t_0$ and $\Delta t>0$;
- backward integration: $t_{\mathrm{end}}<t_0$ and $\Delta t<0$.

`dt_min` and `dt_max` remain positive step-size bounds. A zero step is always invalid.

```cpp
auto problem = ode::make_problem([](double, double y) { return -y; },
                                 1.0, std::exp(-1.0));

ode::Options options;
options.t_end = 0.0;
options.dt = -0.01;

auto solution = ode::solve_ivp(problem, ode::RK4{}, options);
```

## Sampling epochs

For dense output, `t_eval` must be monotonic in the integration direction and contained in the integration interval:

- forward integration uses ascending epochs;
- backward integration uses descending epochs.

The initial and final epochs are included when requested. Fixed-step and adaptive steppers accept signed steps; the optional Eigen-based BDF and Radau IIA steppers also accept nonzero signed steps.

## Verification

`tests/test_backward_integration.cpp` covers a round-trip with a fixed-step method, adaptive dense output with descending epochs, a single requested epoch, invalid directions, and invalid sampling epochs. Eigen-enabled builds also cover BDF and Radau IIA backward integration.
