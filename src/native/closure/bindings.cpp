#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "closure_solver.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_closure, m) {
    py::register_exception<FourierResidualError>(m, "FourierResidualError", PyExc_RuntimeError);
    m.doc() = "Digit closed-chain kinematics";

    py::class_<ClosureSolver>(m, "ClosureSolver")
        .def(py::init<>())
        .def_readonly("last_residual", &ClosureSolver::last_residual)
        .def("solve", &ClosureSolver::solve, py::arg("qout").noconvert(),
             py::arg("stance").noconvert(), py::arg("rotation").noconvert(),
             py::arg("position").noconvert(), py::arg("qin").noconvert());
}
