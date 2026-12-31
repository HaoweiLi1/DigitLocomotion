#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/eigen.h>
#include "alip_controller.hpp"
#include "alip_mpc.hpp"
#include "lowlevelapi.h"

namespace py = pybind11;

template <typename Owner, typename T, size_t N>
py::array_t<T> owned_view(Owner &owner, T (&values)[N]) {
    return py::array_t<T>({N}, {sizeof(T)}, values,
                          py::cast(&owner, py::return_value_policy::reference));
}

template <typename T, size_t N> void checked_assign(T (&values)[N], py::object value) {
    // Numeric lists remain accepted for the existing limits configuration API.
    py::array array = py::isinstance<py::array>(value) ? py::cast<py::array>(value)
                                                       : py::array_t<T>::ensure(value);
    if (!array || !array.dtype().is(py::dtype::of<T>()) || array.ndim() != 1 || array.size() != N ||
        array.strides(0) != sizeof(T))
        throw py::value_error("Expected an exact-length contiguous vector with the declared dtype");
    std::memcpy(values, array.data(), N * sizeof(T));
}

PYBIND11_MODULE(_alip, m) {
    py::register_exception<WalkingIKInfeasible>(m, "WalkingIKInfeasible", PyExc_RuntimeError);
    py::class_<Footstep>(m, "Footstep",
                         "Landing prediction. XY fields are read-only float64 pairs in the "
                         "stance frame, owned by this snapshot.")
        .def_readonly("stance", &Footstep::stance)
        .def_readonly("phase", &Footstep::phase)
        .def_readonly("remaining_s", &Footstep::remaining_s)
        .def_readonly("period_s", &Footstep::period_s)
        .def_readonly("height_m", &Footstep::height_m)
        .def_readonly("width_m", &Footstep::width_m)
        .def_readonly("command", &Footstep::command)
        .def_readonly("position", &Footstep::position)
        .def_readonly("velocity", &Footstep::velocity)
        .def("mpc", &Footstep::mpc, "Return a new float64 XY pair in metres.");

    m.def("alip_mpc_axis", &digit_mpc::solve_axis,
          "Return three bounded foot steps (m) from an impact "
          "[position, momentum/(mass*height)] state.");
    m.def("walking_kinematics",
          [](const Eigen::Matrix<double, 30, 1> &q, double heading, int stance) {
              if (!q.allFinite() || !std::isfinite(heading) || (stance != -1 && stance != 1))
                  throw py::value_error("Expected a finite pose, heading and stance (-1 or 1)");
              Eigen::Vector4d y;
              Eigen::Matrix<double, 4, 30> J;
              Eigen::Matrix<double, 1, 1> h;
              h << heading;
              if (stance == -1) {
                  gen::kin::y_vc_walk_flat_LS(y, q, h);
                  gen::kin::Jy_vc_walk_flat_LS(J.reshaped(120, 1), q, h);
              } else {
                  gen::kin::y_vc_walk_flat_RS(y, q, h);
                  gen::kin::Jy_vc_walk_flat_RS(J.reshaped(120, 1), q, h);
              }
              return py::make_tuple(y, J);
          });
    m.def("com_kinematics", [](const Eigen::Matrix<double, 30, 1> &q) {
        if (!q.allFinite())
            throw py::value_error("Expected a finite pose");
        Eigen::Vector3d p;
        Eigen::Matrix<double, 3, 30> J;
        gen::kin::p_COM(p, q);
        gen::kin::Jp_COM(J.reshaped(90, 1), q);
        return py::make_tuple(p, J);
    });
    m.doc() = "pybind11 digit_controller_pybind plugin"; // optional module docstring

    // digit controller
    py::class_<AlipController>(m, "AlipController")
        .def(py::init<>())
        .def("initialize", &AlipController::initialize)
        .def_readwrite("enable_effective_torque_limits",
                       &AlipController::enable_effective_torque_limits_)
        .def_readonly("torque_limit_events", &AlipController::torque_limit_events_)
        .def_readwrite("enable_mpc", &AlipController::enable_mpc_)
        .def("set_foot_planner", [](AlipController &self, py::function plan) {
            self.foot_planner_ = [plan](const Footstep &step) {
                using Pair = py::array_t<double, py::array::c_style | py::array::forcecast>;
                auto xy = Pair::ensure(plan(py::cast(step, py::return_value_policy::copy)));
                if (!xy || xy.ndim() != 1 || xy.size() != 2 || !std::isfinite(xy.at(0)) ||
                    !std::isfinite(xy.at(1)))
                    throw py::value_error("plan(step) must return two finite coordinates in metres");
                return Vector2d(xy.at(0), xy.at(1));
            };
        }, "Call plan(step) at each replan and copy its XY pair into the controller.")
        .def_property("external_hip_yaw_weight",
                      [](const AlipController &self) { return self.external_hip_yaw_weight_; },
                      [](AlipController &self, double value) {
                          if (!std::isfinite(value) || value < 0.0 || value > 1.0)
                              throw py::value_error("External hip-yaw weight must be in [0,1]");
                          self.external_hip_yaw_weight_ = value;
                      })
        .def_property(
            "external_hip_yaw_target",
            [](const AlipController &self) { return Eigen::Vector2d(self.external_hip_yaw_target_); },
            [](AlipController &self, py::object value) {
                if (!py::isinstance<py::array>(value))
                    throw py::value_error("Hip-yaw targets require a float64 contiguous array (2,)");
                const auto array = py::cast<py::array>(value);
                if (!array.dtype().is(py::dtype::of<double>()) || array.ndim() != 1 ||
                    array.size() != 2 || array.strides(0) != sizeof(double))
                    throw py::value_error("Hip-yaw targets require a float64 contiguous array (2,)");
                const auto *data = static_cast<const double *>(array.data());
                const Eigen::Vector2d target(data[0], data[1]);
                if (!target.allFinite() || target.cwiseAbs().maxCoeff() > 0.04)
                    throw py::value_error("Hip-yaw targets must be finite and within +/-0.04 rad");
                self.external_hip_yaw_target_ = target;
            },
            "[left,right] radians; exact float64 C-contiguous (2,) input, read-only allowed, "
            "copied into controller storage; getter returns an owned copy.")
        .def_readonly("mpc_updates", &AlipController::mpc_updates_)
        .def_readwrite("saturate_walking_ik", &AlipController::saturate_walking_ik_)
        .def_readonly("reach_saturation_steps", &AlipController::walking_saturation_steps_)
        .def_readonly("walking_ik_failure", &AlipController::walking_ik_failure_)
        .def_property("stance_hip_yaw_kp",
                      [](const AlipController &self) { return self.kp_hipyaw_st_tuned_; },
                      [](AlipController &self, double value) {
                          if (!std::isfinite(value) || value < 0.0)
                              throw py::value_error("Stance hip-yaw stiffness must be nonnegative");
                          self.kp_hipyaw_st_tuned_ = value;
                      })
        .def_readwrite("turn_rate", &AlipController::turn_rps_tuned_)
        .def_readwrite("world_velocity_commands", &AlipController::world_velocity_commands_)
        .def_property("heading_correction",
                      [](const AlipController &self) { return self.heading_correction_; },
                      [](AlipController &self, double value) {
                          if (!std::isfinite(value))
                              throw py::value_error("Heading correction must be finite radians");
                          self.heading_correction_ = value;
                      })
        .def_property("landing_offsets",
                      [](const AlipController &self) { return self.landing_offsets_; },
                      [](AlipController &self, const Eigen::Vector3d &values) {
                          if (!values.allFinite() || values[0] < 0 || values[0] >= 1)
                              throw py::value_error("Expected onset phase [0,1), knee and toe radians");
                          self.landing_offsets_ = values;
                      })
        .def_property("swing_toe_differential_rad",
                      [](const AlipController &self) { return self.swing_toe_differential_rad_; },
                      [](AlipController &self, double value) {
                          if (!std::isfinite(value))
                              throw py::value_error("Swing toe differential must be finite radians");
                          self.swing_toe_differential_rad_ = value;
                      })
        .def_property("first_step_scale",
                      [](const AlipController &self) { return self.first_step_scale_; },
                      [](AlipController &self, double value) {
                          if (!std::isfinite(value) || value <= 0.0 || value > 1.0)
                              throw py::value_error("First step scale must be in (0, 1]");
                          self.first_step_scale_ = value;
                      })
        .def_readwrite("step_period", &AlipController::time_step_period_)
        .def_readwrite("walking_height", &AlipController::zH_)
        .def_property("height_rate_m_s",
                      [](const AlipController &self) { return self.height_rate_m_s_; },
                      [](AlipController &self, double value) {
                          if (!std::isfinite(value))
                              throw py::value_error("Height rate must be finite");
                          self.height_rate_m_s_ = value;
                      })
        .def_readwrite("foot_clearance", &AlipController::z_clearance_)
        .def_readwrite("clearance_phase", &AlipController::s_clearance_)
        .def_readwrite("step_width", &AlipController::step_width_)
        .def_readonly("swing_target_m", &AlipController::swing_target_m_)
        .def_readonly("swing_measured_m", &AlipController::swing_measured_m_)
        .def_readonly("raw_width_m", &AlipController::raw_width_m_)
        .def_readonly("planned_width_m", &AlipController::planned_width_m_)
        .def_property("capture_min_width_m",
                      [](const AlipController &self) { return self.capture_min_width_m_; },
                      [](AlipController &self, double value) {
                          if (value != 0.0 && !(value >= 0.1 && value <= self.capture_max_width_m_))
                              throw py::value_error("Capture width must be zero or in [0.1, 0.6] m");
                          self.capture_min_width_m_ = value;
                      })
        .def_property("capture_max_width_m",
                      [](const AlipController &self) { return self.capture_max_width_m_; },
                      [](AlipController &self, double value) {
                          if (!(value >= 0.1 && value >= self.capture_min_width_m_ && value <= 0.6))
                              throw py::value_error("Invalid maximum capture width");
                          self.capture_max_width_m_ = value;
                      })
        .def_readwrite("slope_x", &AlipController::kx_body_)
        .def_readwrite("slope_y", &AlipController::ky_body_)
        .def_readwrite("standing_height", &AlipController::standing_com_height_des_)
        .def_readwrite("sway_yaw", &AlipController::enable_sway_yaw_)
        .def_readwrite("sway_pitch", &AlipController::enable_sway_pitch_)
        .def_readwrite("sway_roll", &AlipController::enable_sway_roll_)
        .def_readwrite("sway_crouch", &AlipController::enable_sway_crouch_)
        .def("set_initial_standing_gains", &AlipController::set_initial_standing_gains)
        .def("set_initial_walking_gains", &AlipController::set_initial_walking_gains)
        .def("update", &AlipController::update, py::arg("command_update"),
             py::arg("q_motors_des_copy").noconvert(), py::arg("qdot_motors_des_copy").noconvert(),
             py::arg("stance_leg_output_copy").noconvert(), py::arg("vel_des"),
             py::arg("observation_update"), py::arg("limits_update"));

    // agility llapi types
    py::class_<llapi_quaternion_t>(m, "Quaternion")
        .def(py::init<>())
        .def_readwrite("w", &llapi_quaternion_t::w)
        .def_readwrite("x", &llapi_quaternion_t::x)
        .def_readwrite("y", &llapi_quaternion_t::y)
        .def_readwrite("z", &llapi_quaternion_t::z);

    py::class_<llapi_observation_t>(m, "Observation")
        .def(py::init<>())
        .def_readwrite("time", &llapi_observation_t::time)
        .def_readwrite("error", &llapi_observation_t::error)
        .def_readwrite("base", &llapi_observation_t::base)
        .def_readwrite("imu", &llapi_observation_t::imu)
        .def_readwrite("motor", &llapi_observation_t::motor)
        .def_readwrite("joint", &llapi_observation_t::joint)
        .def_readwrite("battery_charge", &llapi_observation_t::battery_charge);

    // llapi_observation_t subtypes
    py::class_<llapi_observation_t::Base>(m, "ObsBase")
        .def(py::init<>())
        .def_readwrite("orientation", &llapi_observation_t::Base::orientation)
        .def_property(
            "angular_velocity",
            [](llapi_observation_t::Base &self) { return owned_view(self, self.angular_velocity); },
            [](llapi_observation_t::Base &self, py::object value) {
                checked_assign(self.angular_velocity, value);
            })
        .def_property(
            "linear_velocity",
            [](llapi_observation_t::Base &self) { return owned_view(self, self.linear_velocity); },
            [](llapi_observation_t::Base &self, py::object value) {
                checked_assign(self.linear_velocity, value);
            })
        .def_property(
            "translation",
            [](llapi_observation_t::Base &self) { return owned_view(self, self.translation); },
            [](llapi_observation_t::Base &self, py::object value) {
                checked_assign(self.translation, value);
            });

    py::class_<llapi_observation_t::IMU>(m, "ObsIMU")
        .def(py::init<>())
        .def_readwrite("orientation", &llapi_observation_t::IMU::orientation)
        .def_property(
            "angular_velocity",
            [](llapi_observation_t::IMU &self) { return owned_view(self, self.angular_velocity); },
            [](llapi_observation_t::IMU &self, py::object value) {
                checked_assign(self.angular_velocity, value);
            })
        .def_property(
            "linear_acceleration",
            [](llapi_observation_t::IMU &self) {
                return owned_view(self, self.linear_acceleration);
            },
            [](llapi_observation_t::IMU &self, py::object value) {
                checked_assign(self.linear_acceleration, value);
            })
        .def_property(
            "magnetic_field",
            [](llapi_observation_t::IMU &self) { return owned_view(self, self.magnetic_field); },
            [](llapi_observation_t::IMU &self, py::object value) {
                checked_assign(self.magnetic_field, value);
            });

    py::class_<llapi_observation_t::Motor>(m, "ObsMotor")
        .def(py::init<>())
        .def_property(
            "position",
            [](llapi_observation_t::Motor &self) { return owned_view(self, self.position); },
            [](llapi_observation_t::Motor &self, py::object value) {
                checked_assign(self.position, value);
            })
        .def_property(
            "velocity",
            [](llapi_observation_t::Motor &self) { return owned_view(self, self.velocity); },
            [](llapi_observation_t::Motor &self, py::object value) {
                checked_assign(self.velocity, value);
            })
        .def_property(
            "torque",
            [](llapi_observation_t::Motor &self) { return owned_view(self, self.torque); },
            [](llapi_observation_t::Motor &self, py::object value) {
                checked_assign(self.torque, value);
            });

    py::class_<llapi_observation_t::Joint>(m, "ObsUnactJoints")
        .def(py::init<>())
        .def_property(
            "position",
            [](llapi_observation_t::Joint &self) { return owned_view(self, self.position); },
            [](llapi_observation_t::Joint &self, py::object value) {
                checked_assign(self.position, value);
            })
        .def_property(
            "velocity",
            [](llapi_observation_t::Joint &self) { return owned_view(self, self.velocity); },
            [](llapi_observation_t::Joint &self, py::object value) {
                checked_assign(self.velocity, value);
            });

    py::class_<llapi_limits_t>(m, "Limits")
        .def(py::init<>())
        .def_property(
            "torque_limit",
            [](llapi_limits_t &self) { return owned_view(self, self.torque_limit); },
            [](llapi_limits_t &self, py::object value) {
                checked_assign(self.torque_limit, value);
            })
        .def_property(
            "damping_limit",
            [](llapi_limits_t &self) { return owned_view(self, self.damping_limit); },
            [](llapi_limits_t &self, py::object value) {
                checked_assign(self.damping_limit, value);
            })
        .def_property(
            "velocity_limit",
            [](llapi_limits_t &self) { return owned_view(self, self.velocity_limit); },
            [](llapi_limits_t &self, py::object value) {
                checked_assign(self.velocity_limit, value);
            });

    py::class_<llapi_motor_t>(m, "Motor")
        .def(py::init<>())
        .def_readwrite("torque", &llapi_motor_t::torque)
        .def_readwrite("velocity", &llapi_motor_t::velocity)
        .def_readwrite("damping", &llapi_motor_t::damping);

    PYBIND11_NUMPY_DTYPE(llapi_motor_t, torque, velocity, damping);
    py::dtype dt = py::dtype::of<llapi_motor_t>();
    m.attr("llapi_motor_dtype") = dt;

    py::class_<llapi_command_t>(m, "Command")
        .def(py::init<>())
        .def_property(
            "motors", [](llapi_command_t &self) { return owned_view(self, self.motors); },
            [](llapi_command_t &self, py::object value) { checked_assign(self.motors, value); })
        .def_readwrite("fallback_opmode", &llapi_command_t::fallback_opmode)
        .def_readwrite("apply_command", &llapi_command_t::apply_command);
}
