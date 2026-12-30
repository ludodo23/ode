<img src="assets/wordmark.png" alt="ODE" width="320">

# ode

**Lightweight, header-only C++20 numerical integration.**

`ode` provides explicit Runge–Kutta methods, adaptive step control, dense output, events, persistent sessions, and symplectic Verlet/Yoshida integrators. Optional Eigen-based implicit solvers include BDF, Radau IIA, and Rosenbrock methods.

## Quick start

```cpp
#include "ode.hpp"

auto problem = ode::make_problem(
    [](double, double y) { return -y; }, 0.0, 1.0);

ode::Options options;
options.t_end = 1.0;
options.dt = 0.01;
options.rtol = 1e-8;
options.atol = 1e-10;

auto solution = ode::solve_ivp(problem, ode::RK45{}, options);
```

See the [getting started guide](docs/getting_started.md) for installation, backward integration, tolerances, dense output, and optional Eigen usage.

## Documentation

- [User guide](docs/getting_started.md)
- [Runge–Kutta methods](docs/runge_kutta.md)
- [Symplectic integration](docs/symplectic.md)
- [Implicit solvers](docs/implicit_solvers.md)
- [API reference](docs/api_reference.rst)

## License

ODE is distributed under the CeCILL-C license. See [LICENSE.en](LICENSE.en) or [LICENSE.fr](LICENSE.fr).
