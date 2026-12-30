# Getting Started — `ode.hpp`

> A lightweight, header-only C++20 library for numerical integration by [Ludovic Andrieux](https://github.com/ludodo23).
>
> License: CeCILL-C.

## Installation

### Requirements

- A C++20 compiler.
- CMake 3.20 or newer when building the tests or documentation.
- Eigen 3.4 or newer only for the optional implicit steppers (`BDF`, `RadauIIA`, and `Rosenbrock`).

The library is header-only: applications include `ode.hpp` and do not need to link a compiled ODE library.

### Build from source with Conan

From the repository root, install the default dependency-free configuration:

```bash
conan install . --build=missing -s compiler.cppstd=gnu20
```

On Windows, use `-s compiler.cppstd=20` instead. To enable Eigen and the implicit steppers:

```bash
conan install . --build=missing -s compiler.cppstd=gnu20 -o with_eigen=True
```

Configure and run the test suite with the generated Conan toolchain:

```bash
cmake -S . -B build/Release \
  -DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build/Release --target ode_tests -j2
ctest --test-dir build/Release --output-on-failure
```

For an Eigen build, configure with `-DODE_WITH_EIGEN=ON` as well. The CMake target is an interface target, so downstream CMake projects can use:

```cmake
target_link_libraries(your_target PRIVATE ode)
```

When consuming the Conan package, include `ode.hpp` and link the package's interface target through your build system. The optional Eigen configuration propagates `ODE_WITH_EIGEN=1` to consumers.

## Quick start

The following example integrates $y^{\prime}=-y$ with an adaptive Runge–Kutta method:

```cpp
#include <cmath>
#include <iostream>

#include "ode.hpp"

int main()
{
    auto problem = ode::make_problem(
        [](double, double y) { return -y; },
        0.0, 1.0);

    ode::Options options;
    options.t_end = 1.0;
    options.dt = 0.01;
    options.rtol = 1e-8;
    options.atol = 1e-10;

    auto solution = ode::solve_ivp(problem, ode::RK45{}, options);
    if (!solution.success) {
        std::cerr << solution.message << '\n';
        return 1;
    }

    std::cout << solution.y.back() << '\n';       // approximately exp(-1)
    std::cout << solution.t.back() << '\n';       // 1.0
}
```

`make_problem(f, t0, y0)` describes a first-order problem $y^{\prime}=f(t,y)$. The method tag selects the stepper, controller, and sampler; `solve_ivp` returns a `Solution` containing the sampled times and states.

## Key concepts

### Problems and methods

- Use `make_problem` for general first-order systems.
- Use `make_separable(accel, x0, v0, t0)` for separable second-order systems $x^{\prime\prime}=a(x)$, which are supported by the symplectic `Verlet` and `Yoshida` methods.
- Explicit methods include `Euler`, `RK2`, `RK4`, `RK23`, `RK45`, and `DOP853`.
- `Verlet` and `Yoshida` use fixed steps and require a separable problem.
- With Eigen enabled, `BDF`, `RadauIIA`, and `Rosenbrock` provide implicit integration for stiff problems.

Methods with a `Dense` suffix, such as `RK45Dense` and `DOP853Dense`, sample the solution at the requested `t_eval` epochs. Without a dense method, the default sampler stores the accepted integration steps.

### Options and tolerances

`ode::Options` controls the integration:

| Option | Meaning |
| --- | --- |
| `t_end` | Final time. It may be smaller than `t0` for backward integration. |
| `dt` | Initial step for adaptive methods, or the fixed step for fixed-step methods. Its sign must match the integration direction. |
| `rtol`, `atol` | Relative and absolute error tolerances used by adaptive controllers. |
| `dt_min`, `dt_max` | Positive bounds on the adaptive step magnitude. |
| `max_steps` | Maximum number of accepted and rejected attempts. |
| `t_eval` | Optional sampling epochs for a dense method. |
| `pi_kp`, `pi_ki` | Optional proportional and integral gains for the adaptive PI controller. The default `pi_ki = 0` preserves I-controller behavior. |

Adaptive methods estimate a local error and adjust the step to satisfy the tolerances. Smaller `rtol` and `atol` generally require more steps. See [Adaptive validation](adaptive_validation.md) for the controller and rejection semantics.

### Results and diagnostics

A `Solution` provides:

- `success` and `message` for integration status and diagnostics;
- `t` and `y` for sampled times and states;
- `yp` for velocity states of separable/second-order problems;
- `n_steps` and `n_rejected` for step statistics;
- event data when events are supplied.

Expected failures are reported through `success = false` rather than exceptions. Check the message before using the result.

## Backward integration

Set `t_end` before `t0` and use a negative `dt`:

```cpp
auto problem = ode::make_problem(
    [](double, double y) { return -y; },
    1.0, std::exp(-1.0));

ode::Options options;
options.t_end = 0.0;
options.dt = -0.01;
options.rtol = 1e-8;
options.atol = 1e-10;

auto solution = ode::solve_ivp(problem, ode::RK45{}, options);
```

For dense output in reverse, provide `t_eval` in descending order. See [Backward integration](backward_integration.md) for validation rules and examples.

## Optional Eigen solvers

Enable Eigen with CMake `-DODE_WITH_EIGEN=ON` or Conan `-o with_eigen=True`. The implicit method tags are not declared in the default build.

```cpp
auto problem = ode::make_problem(
    [](double, double y) { return -1000.0 * y; },
    0.0, 1.0);

ode::Options options;
options.t_end = 1.0;
options.dt = 0.01;

auto solution = ode::solve_ivp(problem, ode::BDF{}, options);
```

An analytic Jacobian can be supplied with `ode::with_jacobian`; otherwise the shared provider uses finite differences. See [Implicit solver and Jacobian contracts](implicit_solvers.md), [BDF](bdf.md), and [Radau IIA](radau_iia.md) for method-specific details.
