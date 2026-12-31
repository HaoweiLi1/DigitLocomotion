# Closed-chain Kinematics

[← Native](../README.md) · [Fourier reference](../../reference/README.md)

The closure solver uses Pinocchio and GSL to solve Digit's constrained leg coordinates and
Jacobians for Fourier reference generation.

| Path | Responsibility |
| :--- | :--- |
| [bindings.cpp](bindings.cpp) | Python interface |
| [include/closure_solver.hpp](include/closure_solver.hpp), [src/closure_solver.cpp](src/closure_solver.cpp) | Solver state and numerical solve |
| [include/kinematics.hpp](include/kinematics.hpp), [src/kinematics.cpp](src/kinematics.cpp) | Kinematic model and Jacobians |
| [include/constraints.hpp](include/constraints.hpp), [src/constraints.cpp](src/constraints.cpp) | Closed-chain constraints |
| [include/transforms.hpp](include/transforms.hpp) | Coordinate transforms |

The root build selects dependencies from the project Conda environment and records the model
resource path in the extension. See [installation](../../../install/README.md).
