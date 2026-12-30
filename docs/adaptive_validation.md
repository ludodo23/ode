# Adaptive validation audit

## Scope

Audit of adaptive error control and dense output for issues #22 and #36.

## Numerical assumptions

- State types satisfy `StateType`: scalar states or vector-like states with addition and scalar multiplication.
- The embedded error norm is the RMS of component-wise errors normalized by $\mathrm{atol}+\mathrm{rtol}\max(|y|,|y_{\mathrm{next}}|)$.
- `AdaptiveController` is an I-controller by default (`pi_kp = 1`, `pi_ki = 0`) with safety factor $0.9$, step factor clamped to $[0.2,10]$, exponent $1/q$, and step magnitude clamped to $[h_{\min},h_{\max}]$.
- `Options::pi_kp` and `Options::pi_ki` configure optional PI control. For normalized error $e_n$ and error order $q$, the step factor is $0.9\,e_n^{-k_p/q}(e_{\mathrm{previous}})^{k_i/q}$, where $e_{\mathrm{previous}}$ is the error from the last accepted step. The first step has no integral term, and rejected attempts do not replace that history.
- `Options::pi_kp` and `Options::pi_ki` must be finite and non-negative. Invalid values produce `Invalid PI controller gains`; the existing step-factor and `dt` bounds still apply.
- Moderate gains such as `pi_kp = 0.7` and `pi_ki = 0.4` provide a PI configuration for comparison with the default I-controller. Aggressive integral gains can reduce the step excessively and are not recommended.
- Rejected steps do not update the accepted state or the sampler.
- When `max_steps` is non-negative, it bounds the total number of accepted and rejected attempts.
- Dense output is method-specific. `TEvalSampler` expects `t_eval` values sorted in the integration direction (ascending for forward integration and descending for backward integration), and uses dense output when available, with linear interpolation as a fallback.

## Audit results

- Rejected steps: rejected attempts are counted, but only accepted steps are stored in the solution. Covered by `Adaptive - rejected steps are excluded from solution`.
- Minimum step: a rejected step that cannot be reduced fails explicitly. Covered by #27.
- Incomplete integration: integration that does not reach `t_end` returns `success=false`. Covered by #28.
- Nonfinite RHS or error: NaN and infinity lead to rejection and explicit failure with no accepted step. Covered by `Adaptive - nonfinite RHS fails explicitly`.
- Dense output after rejected steps: requested epochs are preserved and remain accurate. Covered by `Adaptive - dense output remains accurate after rejected steps`.

No production code change was required; the existing implementation already handles these cases.

## Verification

- `conan install . --build=missing -s compiler.cppstd=gnu20`
- `cmake -S . -B build/Release -DCMAKE_TOOLCHAIN_FILE=build/Release/generators/conan_toolchain.cmake -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON`
- `cmake --build build/Release -j4`
- `ctest --test-dir build/Release --output-on-failure`.

Current regression coverage is provided by the default and Eigen CTest suites, including `tests/test_adaptive_safety.cpp`, `tests/test_adaptive_validation.cpp`, and `tests/test_pi_controller.cpp`. Documentation changes are validated separately with Doxygen and Sphinx.
