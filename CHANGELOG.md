# Changelog

## 0.2.0

### Added
- Backward time integration, descending `t_eval`, and signed adaptive controllers (#29).
- Event detection with direction filtering, terminal events, simultaneous roots, and augmented states (#23).
- Persistent integration sessions with successive deadlines, checkpoints, restoration, and reset semantics (#43).

### Fixed
- Validate integration options, sampling epochs, and non-finite states (#30, #31).
- Reject incompatible problems for symplectic steppers (#32).

### Tests
- Cover adaptive rejection termination, incomplete integration reporting, and adaptive error and dense-output behavior (#22, #27, #28).
