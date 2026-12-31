# Native Controllers & Kinematics

[← Project](../../README.md) · [Build](../../install/README.md#3-build-native-extensions) · [Tests](../../tests/README.md)

C++14 components supply ALIP/MPC control and closed-chain kinematics through pybind11.
The CMake build in `install/` writes the extensions to `src/native/`.

| Directory | Owns |
| :--- | :--- |
| [alip/](alip/README.md) | Standing/walking control, ALIP-MPC, target IK and generated model equations |
| [closure/](closure/README.md) | Pinocchio/GSL closed-chain pose and Jacobian solver |

The ALIP bridge uses 20 motor and 10 passive coordinates. Python bindings specify shape, dtype,
layout and ownership of buffers. Native tests cover the supported model and numerical mappings.
The closure build embeds the checkout's resource path; rebuild after relocation.

[Low-level API license](alip/include/llapi/lowlevelapi.h) · [Architecture](../../docs/architecture.md)
