#ifndef PYBIND_WRAPPER_CPP
#define PYBIND_WRAPPER_CPP

#include "closure_solver.hpp"

ClosureSolver::ClosureSolver() {
    const std::string urdf_filename =
        std::string(DIGITRL_ROOT_PATH) +
        "/models/digit/digit-v3-armfixedspecific-floatingbase-springfixed.urdf";
    gsl_set_error_handler_off();

    pinocchio::urdf::buildModel(urdf_filename, model);

    model.gravity.linear()(2) = -9.806;

    // the joint axis of rotation
    // 1 for Rx, 2 for Ry, 3 for Rz
    // 4 for Px, 5 for Py, 6 for Pz
    // Joint coordinate types are explicit inputs to the closure constraints.
    Eigen::VectorXi jtype(model.nq);
    jtype << 4, 5, 6, 1, 2, 3, 3, 3, -3, 3, 2, 3, 3, 3, 3, 2, 3, 3, 2, 3, 3, 3, 3, -3, 3, 2, 3, 3,
        3, 3, 2, 3, 3, 2, 3, 3;

    Data data(model);

    // ignore friction for now
    model.friction.setZero();

    // manually import motor inertia
    model.rotorInertia(model.getJointId("left_hip_roll") - 1) = 0.173823936;
    model.rotorInertia(model.getJointId("left_hip_yaw") - 1) = 0.067899975;
    model.rotorInertia(model.getJointId("left_hip_pitch") - 1) = 0.1204731904;
    model.rotorInertia(model.getJointId("left_knee") - 1) = 0.1204731904;
    model.rotorInertia(model.getJointId("left_toe_A") - 1) = 0.036089475;
    model.rotorInertia(model.getJointId("left_toe_B") - 1) = 0.036089475;
    model.rotorInertia(model.getJointId("right_hip_roll") - 1) = 0.173823936;
    model.rotorInertia(model.getJointId("right_hip_yaw") - 1) = 0.067899975;
    model.rotorInertia(model.getJointId("right_hip_pitch") - 1) = 0.1204731904;
    model.rotorInertia(model.getJointId("right_knee") - 1) = 0.1204731904;
    model.rotorInertia(model.getJointId("right_toe_A") - 1) = 0.036089475;
    model.rotorInertia(model.getJointId("right_toe_B") - 1) = 0.036089475;

    cdata = std::make_unique<ConstraintsData>(&model, jtype);
}

void ClosureSolver::solve(py::array_t<double> qout, py::array_t<double> StanceLeg_in,
                          py::array_t<double> stance_R_in, py::array_t<double> stance_p_in,
                          const py::array_t<double> qin) {
    py::buffer_info buf1 = qout.request();
    py::buffer_info buf2 = StanceLeg_in.request();
    py::buffer_info buf3 = stance_R_in.request();
    py::buffer_info buf4 = stance_p_in.request();
    py::buffer_info buf5 = qin.request();

    if (buf2.size != 1 || buf1.size != model.nq || buf5.size != model.nq || buf3.size != 9 ||
        buf4.size != 3) {
        throw std::runtime_error("Wrong input shapes!");
    }

    for (auto *buf : {&buf1, &buf2, &buf3, &buf4, &buf5}) {
        if (buf->ndim != 1 || buf->strides[0] != sizeof(double) ||
            buf->format != py::format_descriptor<double>::format())
            throw std::invalid_argument("Fourier solver requires contiguous float64 vectors");
        for (ssize_t i = 0; i < buf->size; ++i)
            if (!std::isfinite(static_cast<double *>(buf->ptr)[i]))
                throw std::invalid_argument("Non-finite Fourier solver input");
    }
    if (buf1.readonly)
        throw std::invalid_argument("Fourier solver output must be writable");
    double *ptr1 = (double *)buf1.ptr;
    double *ptr2 = (double *)buf2.ptr;
    double *ptr3 = (double *)buf3.ptr;
    double *ptr4 = (double *)buf4.ptr;
    double *ptr5 = (double *)buf5.ptr;

    Eigen::VectorXd q = Eigen::VectorXd::Zero(model.nq);
    for (int i = 0; i < model.nq; i++) {
        q(i) = ptr5[i];
    }

    if (ptr2[0] != -1 && ptr2[0] != 1)
        throw std::invalid_argument("Stance must be -1 (left) or 1 (right)");
    char StanceLeg = 'L';
    if (ptr2[0] == 1) {
        StanceLeg = 'R';
    }

    Eigen::MatrixXd stance_R(3, 3);
    stance_R(0, 0) = ptr3[0];
    stance_R(0, 1) = ptr3[1];
    stance_R(0, 2) = ptr3[2];
    stance_R(1, 0) = ptr3[3];
    stance_R(1, 1) = ptr3[4];
    stance_R(1, 2) = ptr3[5];
    stance_R(2, 0) = ptr3[6];
    stance_R(2, 1) = ptr3[7];
    stance_R(2, 2) = ptr3[8];

    Eigen::VectorXd stance_p(3);
    stance_p(0) = ptr4[0];
    stance_p(1) = ptr4[1];
    stance_p(2) = ptr4[2];

    if ((stance_R.transpose() * stance_R - Eigen::Matrix3d::Identity()).norm() > 1e-6 ||
        std::abs(stance_R.determinant() - 1) > 1e-6)
        throw std::invalid_argument("Stance rotation must be orthonormal");
    cdata->set_stance_foot_T(StanceLeg, stance_R, stance_p);

    cdata->setupJointPosition(q);
    last_residual = cdata->get_c().cwiseAbs().maxCoeff();
    if (!q.allFinite() || !std::isfinite(last_residual))
        throw std::runtime_error("Non-finite Fourier closure solution");
    if (last_residual > 1e-8)
        throw FourierResidualError("Fourier closure solver residual exceeds 1e-8");

    for (int i = 0; i < model.nq; i++) {
        ptr1[i] = q(i);
    }
}

#endif // PYBIND_WRAPPER_CPP
