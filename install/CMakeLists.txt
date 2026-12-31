cmake_minimum_required(VERSION 3.18)
project(DigitLocomotion LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(DIGIT_TIME_ONLY_STANCE "Use the simulation-only time-based stance scheduler" ON)
option(DIGIT_BUILD_TESTS "Build real-model controller tests" ON)
option(DIGIT_BUILD_FOURIER "Build the Pinocchio/GSL closed-chain solver" ON)

find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development)
execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE PYBIND_CMAKE OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE PB_STATUS)
if(NOT PB_STATUS EQUAL 0)
    message(FATAL_ERROR "Install pybind11 in the selected Python environment")
endif()
list(PREPEND CMAKE_PREFIX_PATH "${PYBIND_CMAKE}")
find_package(pybind11 CONFIG REQUIRED)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)

# This file lives in install/; sources, tests and outputs are addressed from the repository root.
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
set(ALIP "${ROOT}/src/native/alip")
set(NATIVE_OUTPUT "${ROOT}/src/native")
file(GLOB KIN_SOURCES CONFIGURE_DEPENDS "${ALIP}/src/gen/kin/*.cc")
file(GLOB DYN_SOURCES CONFIGURE_DEPENDS "${ALIP}/src/gen/dyn/*.cc")
if(NOT KIN_SOURCES)
    message(FATAL_ERROR "Generated Digit kinematics sources are required")
endif()
add_library(locomotion_core OBJECT
    "${ALIP}/src/controller/alip_controller.cpp"
    "${ALIP}/src/controller/math_utils.cpp"
    "${ALIP}/src/controller/standing.cpp"
    "${ALIP}/src/controller/walking.cpp"
    "${ALIP}/src/controller/telemetry.cpp" ${KIN_SOURCES} ${DYN_SOURCES})
target_link_libraries(locomotion_core PUBLIC Eigen3::Eigen pybind11::headers Python::Python)
target_include_directories(locomotion_core PUBLIC
    "${ALIP}/include" "${ALIP}/include/controller" "${ALIP}/include/llapi")
# The generated sources include <eigen3/Eigen/Dense>.
get_target_property(EIGEN_DIRS Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
foreach(EIGEN_DIR IN LISTS EIGEN_DIRS)
    get_filename_component(EIGEN_PARENT "${EIGEN_DIR}" DIRECTORY)
    target_include_directories(locomotion_core PUBLIC "${EIGEN_PARENT}")
endforeach()
target_compile_definitions(locomotion_core PRIVATE
    DIGITRL_ENABLE_TIME_ONLY_STANCE=$<BOOL:${DIGIT_TIME_ONLY_STANCE}>)
target_compile_options(locomotion_core PRIVATE -Wall -Wextra -Wno-unused-parameter)
pybind11_add_module(_alip "${ALIP}/bindings.cpp")
target_link_libraries(_alip PRIVATE locomotion_core)
set_target_properties(_alip PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${NATIVE_OUTPUT}")

if(DIGIT_BUILD_TESTS)
    enable_testing()
    add_executable(native_contracts "${ROOT}/tests/native_contracts.cpp")
    target_link_libraries(native_contracts PRIVATE locomotion_core pybind11::embed)
    target_compile_definitions(native_contracts PRIVATE
        DIGITRL_ENABLE_TIME_ONLY_STANCE=$<BOOL:${DIGIT_TIME_ONLY_STANCE}>)
    foreach(case mapping frames indexes_limits configuration toe analytic alip ik
                 numeric_torque scheduler_control arm swing_toe_targets native_yaw_targets
                 reach_saturation
                 logging_and_missing_history)
        add_test(NAME ${case} COMMAND native_contracts ${case})
    endforeach()
endif()

if(DIGIT_BUILD_FOURIER)
    find_package(pinocchio 2.6 REQUIRED CONFIG)
    find_package(GSL REQUIRED)
    set(CLOSURE "${ROOT}/src/native/closure")
    pybind11_add_module(_closure "${CLOSURE}/bindings.cpp"
        "${CLOSURE}/src/closure_solver.cpp" "${CLOSURE}/src/constraints.cpp"
        "${CLOSURE}/src/kinematics.cpp")
    target_include_directories(_closure PRIVATE "${CLOSURE}/include")
    target_link_libraries(_closure PRIVATE pinocchio::pinocchio GSL::gsl GSL::gslcblas)
    target_compile_definitions(_closure PRIVATE DIGITRL_ROOT_PATH="${ROOT}")
    set_target_properties(_closure PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${NATIVE_OUTPUT}")
endif()
