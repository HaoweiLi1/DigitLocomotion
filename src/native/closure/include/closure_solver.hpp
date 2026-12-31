#ifndef PYBIND_WRAPPER_HPP
#define PYBIND_WRAPPER_HPP

#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include "constraints.hpp"

using namespace pinocchio;

namespace py = pybind11;

struct FourierResidualError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

class ClosureSolver {
  public:
    Model model;
    std::unique_ptr<ConstraintsData> cdata;

    double last_residual = 0;
    ClosureSolver();

    void solve(py::array_t<double> qout, py::array_t<double> StanceLeg_in,
               py::array_t<double> stance_R_in, py::array_t<double> stance_p_in,
               const py::array_t<double> qin);
};

#endif // PYBIND_WRAPPER_HPP
