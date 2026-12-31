# ALIP Native Controller

[← Native](../README.md) · [Python reference](../../reference/README.md) · [Tests](../../../tests/README.md)

| Path | Responsibility |
| :--- | :--- |
| [bindings.cpp](bindings.cpp) | Python/native buffer and controller interface |
| [include/controller/](include/controller/) | Controller interfaces and trajectory helpers |
| [src/controller/](src/controller/) | Standing, walking, IK, effort and support timing |
| [alip_mpc.hpp](include/controller/alip_mpc.hpp) | Bounded ALIP foot-placement QP |
| [include/gen/](include/gen/), [src/gen/](src/gen/) | Generated kinematics and dynamics |
| [include/llapi/](include/llapi/) | Original low-level interface definitions |

Build through the [root CMake configuration](../../../install/CMakeLists.txt). Generated equations retain
their original source notices. [Controller parameters](../../../configs/README.md) supply gait and
effort settings through the Python wrapper.
