# Event detection

## Declaring events

An event is declared with `Event<S>`. Its callback must satisfy `EventFunction<S>`:

```cpp
g(t, state) -> double
```

The optional fourth argument of `solve_ivp` accepts a `std::vector<Event<S>>`:

```cpp
std::vector<ode::Event<double>> events;
events.emplace_back([](double, const double& y) { return y - 0.5; }, 0, true);

auto solution = ode::solve_ivp(problem, ode::RK23Dense{}, options, events);
```

`direction` is evaluated along the integration direction:

- `0`: both crossing directions;
- `+1`: negative to positive;
- `-1`: positive to negative.

For backward integration, the direction is reversed accordingly. `terminal=true` stops integration at the first terminal root.

For second-order and separable problems, the callback receives the complete `AugmentedState<S>`; declare the events as `Event<AugmentedState<S>>`.

## Results

`Solution<S>` contains:

- `t_events`: event times;
- `y_events`: event states;
- `yp_events`: event velocities for augmented states;
- `event_indices`: indices of the corresponding input events;
- `terminal_events`: whether each event is terminal.

A terminal event returns `success=true` and `message="Terminal event"`. Events at the initial time are recorded once; a terminal initial event stops with zero steps. Non-finite event values fail with `message="Non-finite event"`.

## Numerical assumptions

- Events are evaluated only after accepted steps; rejected adaptive trials do not create events.
- Root refinement uses the step dense output when available, otherwise linear state interpolation.
- At most one transversal root per event per step is assumed. Tangential or identically zero event functions do not create additional crossings.
- Simultaneous roots are preserved, including nonterminal roots at the same time as a terminal root.
- If a terminal event occurs before all requested `t_eval` epochs, integration stops at that event.

## Verification

`tests/test_events.cpp` covers nonterminal roots, direction filtering, terminal truncation, simultaneous roots, adaptive dense output, augmented states, backward integration, initial terminal events, and non-finite values.
