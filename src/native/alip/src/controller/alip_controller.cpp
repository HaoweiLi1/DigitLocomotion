// Controller configuration, observation conversion and stance scheduling.
#include "alip_controller.hpp"
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Eigen;

AlipController::AlipController() {}
AlipController::~AlipController() {}

void AlipController::initialize(const int mode, const int flag_torque_only) {
    if (mode < 0 || mode > 2 || (flag_torque_only != 0 && flag_torque_only != 1))
        throw std::invalid_argument("Invalid controller mode or torque-only flag");
    ctrl_mode_ = mode;
    torque_only_ = flag_torque_only;
    flag_standing_first_iter_ = true;
    flag_walking_first_iter_ = true;
    stance_switch_ = false;
    stance_leg_ = -1;
    time_digit_prev_ = 0;
    command_update_prev_ = {};
    x_offset_filtered_ = y_offset_filtered_ = z_offset_filtered_ = 0;
    yaw_offset_filtered_ = pitch_offset_filtered_ = roll_offset_filtered_ = 0;
    sway_yaw_start_ = sway_pitch_start_ = sway_roll_start_ = sway_crouch_start_ = true;
    sway_yaw_dir_ = sway_pitch_dir_ = sway_roll_dir_ = sway_crouch_dir_ = 1;
    torque_limit_events_ = 0;
    walking_saturation_steps_ = 0;
    world_velocity_commands_ = false;
    height_rate_m_s_ = 0.0;
    get_config_parameters();
    return;
}

int AlipController::get_ctrl_mode() {
    return ctrl_mode_;
}
void AlipController::set_ctrl_mode(int mode) {
    ctrl_mode_ = mode;
}

void AlipController::update(llapi_command_t &command_update, py::array_t<double> q_motors_des_copy,
                            py::array_t<double> qdot_motors_des_copy,
                            py::array_t<double> stance_leg_output_copy,
                            const py::array_t<double> vel_des,
                            const llapi_observation_t &observation_update,
                            const llapi_limits_t *const limits_update) {
    double time_digit;
    py::buffer_info buf1 = q_motors_des_copy.request();
    py::buffer_info buf2 = qdot_motors_des_copy.request();
    py::buffer_info buf3 = stance_leg_output_copy.request();
    py::buffer_info buf4 = vel_des.request();
    if (buf1.size != NUM_MOTORS || buf2.size != NUM_MOTORS || buf3.size != 1) {
        throw std::runtime_error("Input shapes must match!");
    }
    if (buf4.size != 2) {
        throw std::runtime_error("Need two desired velocity inputs!");
    }
    // Binding must also use noconvert() on the three output arguments.
    if (buf1.ndim != 1 || buf2.ndim != 1 || buf3.ndim != 1 || buf4.ndim != 1 ||
        q_motors_des_copy.strides(0) != sizeof(double) ||
        qdot_motors_des_copy.strides(0) != sizeof(double) ||
        stance_leg_output_copy.strides(0) != sizeof(double) ||
        vel_des.strides(0) != sizeof(double) || buf1.readonly || buf2.readonly || buf3.readonly) {
        throw std::runtime_error(
            "Expected contiguous float64 vectors; output vectors must be writable");
    }
    if (limits_update == nullptr) {
        throw std::runtime_error("Null motor limits");
    }
    double *ptr1 = (double *)buf1.ptr;
    double *ptr2 = (double *)buf2.ptr;
    double *ptr3 = (double *)buf3.ptr;
    double *ptr4 = (double *)buf4.ptr;
    Matrix<double, NUM_MOTORS, 1> q_motors_des, qdot_motors_des;
    q_motors_des.setZero();
    qdot_motors_des.setZero();
    int stance_leg_output = -1;
    vel_x_des_filtered_ = ptr4[0];
    vel_y_des_filtered_ = ptr4[1];
    Matrix<double, constants::NUM_Q_ALL, 1> q_all, qdot_all;
    Matrix<double, NUM_MOTORS, 1> q_motors, qdot_motors;
    Matrix<double, NUM_UNACT_JOINTS, 1> q_joints, qdot_joints;
    AlipController::extract_observation(time_digit, q_all, qdot_all, q_motors, qdot_motors,
                                        q_joints, qdot_joints, observation_update, limits_update);
    if (!std::isfinite(ptr4[0]) || !std::isfinite(ptr4[1]))
        throw std::invalid_argument("Desired velocity must be finite");
    for (int i = 0; i < NUM_MOTORS; ++i)
        if (!std::isfinite(limits_update->torque_limit[i]) || limits_update->torque_limit[i] <= 0 ||
            !std::isfinite(limits_update->damping_limit[i]) ||
            limits_update->damping_limit[i] < 0 ||
            !std::isfinite(limits_update->velocity_limit[i]) ||
            limits_update->velocity_limit[i] <= 0)
            throw std::invalid_argument("Invalid motor limits");
    llapi_command_t candidate_command = command_update;
    switch (ctrl_mode_) {
    case CTRL_MODE::STANDING_ANALYTIC:
        AlipController::standing_analytic_update(candidate_command, time_digit, q_all, qdot_all,
                                                 q_motors, qdot_motors, limits_update);
        break;
    case CTRL_MODE::STANDING_NUMERIC:
        AlipController::standing_numeric_update(candidate_command, time_digit, q_all, qdot_all,
                                                q_motors, qdot_motors, q_joints, qdot_joints,
                                                limits_update);
        break;
    case CTRL_MODE::WALKING:
        AlipController::walking_update(candidate_command, q_motors_des, qdot_motors_des,
                                       stance_leg_output, time_digit, q_all, qdot_all, q_motors,
                                       qdot_motors, q_joints, limits_update);
        break;
    }
    for (int i = 0; i < NUM_MOTORS; ++i) {
        auto &motor = candidate_command.motors[i];
        const double damping_effort = motor.damping * (motor.velocity - qdot_motors[i]);
        const double effort = motor.torque + damping_effort;
        if (!std::isfinite(effort))
            throw std::runtime_error("Non-finite motor command");
        if (enable_effective_torque_limits_) {
            const double bound = limits_update->torque_limit[i];
            const double applied = std::min(std::max(effort, -bound), bound);
            if (applied != effort)
                ++torque_limit_events_;
            motor.torque = applied - damping_effort;
        }
    }
    command_update = candidate_command;
    command_update_prev_ = command_update;
    time_digit_prev_ = time_digit;
    for (int i = 0; i < NUM_MOTORS; i++) {
        ptr1[i] = q_motors_des(i);
        ptr2[i] = qdot_motors_des(i);
    }
    ptr3[0] = stance_leg_output;
}

void AlipController::print_standing_gains() {
    std::cout << "\n----- STANDING GAINS ------\n";
    std::cout << "Kp_hiproll_stand: " << kp_hiproll_stand_tuned_
              << ", Kp_hipyaw_stand: " << kp_hipyaw_stand_tuned_
              << ", Kp_hippitch_stand: " << kp_hippitch_stand_tuned_
              << ", Kp_knee_stand: " << kp_knee_stand_tuned_
              << ", Kp_toe_stand: " << kp_toe_stand_tuned_;
    std::cout << "\nKp_lateral_stand: " << kp_lateral_stand_tuned_
              << ", Kd_lateral_stand: " << kd_lateral_stand_tuned_ << "\n";
    std::cout << "\nKp_knee_comp_stand: " << kp_knee_comp_stand_tuned_
              << ", Kd_knee_comp_stand: " << kd_knee_comp_stand_tuned_ << "\n\n";
    return;
}

void AlipController::set_initial_standing_gains() {
    kp_hiproll_stand_tuned_ = kp_hiproll_stand_base_;
    kp_hipyaw_stand_tuned_ = kp_hipyaw_stand_base_;
    kp_hippitch_stand_tuned_ = kp_hippitch_stand_base_;
    kp_knee_stand_tuned_ = kp_knee_stand_base_;
    kp_toe_stand_tuned_ = kp_toe_stand_base_;
    kp_shoulderroll_stand_tuned_ = kp_shoulderroll_stand_base_;
    kp_shoulderpitch_stand_tuned_ = kp_shoulderpitch_stand_base_;
    kp_shoulderyaw_stand_tuned_ = kp_shoulderyaw_stand_base_;
    kp_elbow_stand_tuned_ = kp_elbow_stand_base_;
    kp_lateral_stand_tuned_ = kp_lateral_stand_base_;
    kd_lateral_stand_tuned_ = kd_lateral_stand_base_;
    kp_knee_comp_stand_tuned_ = kp_knee_comp_stand_base_;
    kd_knee_comp_stand_tuned_ = kd_knee_comp_stand_base_;
    return;
}

void AlipController::set_initial_walking_gains() {
    kp_hiproll_sw_tuned_ = kp_hiproll_sw_base_;
    kp_hipyaw_sw_tuned_ = kp_hipyaw_sw_base_;
    kp_hippitch_sw_tuned_ = kp_hippitch_sw_base_;
    kp_knee_sw_tuned_ = kp_knee_sw_base_;
    kp_toe_sw_tuned_ = kp_toe_sw_base_;
    kp_hiproll_st_tuned_ = kp_hiproll_st_base_;
    kp_hipyaw_st_tuned_ = kp_hipyaw_st_base_;
    kp_hippitch_st_tuned_ = kp_hippitch_st_base_;
    kp_knee_st_tuned_ = kp_knee_st_base_;
    kp_toe_st_tuned_ = kp_toe_st_base_;
    kp_shoulderroll_tuned_ = kp_shoulderroll_base_;
    kp_shoulderpitch_tuned_ = kp_shoulderpitch_base_;
    kp_shoulderyaw_tuned_ = kp_shoulderyaw_base_;
    kp_elbow_tuned_ = kp_elbow_base_;
    return;
}

bool AlipController::get_config_parameters() {
    mass_ = 46.2104;
    standing_roll_des_analytic_ = 0.0;
    standing_pitch_des_analytic_ = 0.0;
    LA_des_analytic_ = 0.619;
    LL_des_analytic_ = 0.80;
    standing_com_height_des_ = 0.98;
    step_width_standing_des_ = 0.3;
    time_step_period_ = 0.3;
    kf_sample_time_ = 0.001;
    zH_ = 0.95;
    z_clearance_ = 0.1;
    s_clearance_ = 0.5;
    step_width_ = 0.3;
    u_knee_comp_ = 150;
    u_hiproll_comp_ = 30;
    fp_type_ = "1step";
    mu_ = 1.0;
    kx_body_ = 0.0;
    ky_body_ = 0.0;
    dt_opt_mpc_ = 0.01;
    N_step_horizon_mpc_ = 4;
    ufp_x_max_ = 0.7;
    ufp_y_min_ = 0.1;
    ufp_y_max_ = 0.6;
    max_iter_ik_ = 20;
    tol_ik_ = 0.0001;
    ik_threshold_ = 0.005;
    scale_delta_ik_ = 0.1;
    target_type_ = "keyboard";
    x_offset_base_ = 0.0;
    y_offset_base_ = 0.0;
    z_offset_base_ = 0.0;
    yaw_offset_base_ = 0.0;
    pitch_offset_base_ = 0.0;
    roll_offset_base_ = 0.0;
    x_offset_inc_ = 0.0;
    y_offset_inc_ = 0.0;
    z_offset_inc_ = 0.0;
    yaw_offset_inc_ = 0.0;
    pitch_offset_inc_ = 0.0;
    roll_offset_inc_ = 0.0;
    x_offset_min_ = -0.5;
    y_offset_min_ = -0.05;
    z_offset_min_ = -0.4;
    yaw_offset_min_ = -0.5;
    pitch_offset_min_ = -0.5;
    roll_offset_min_ = -0.5;
    x_offset_max_ = 0.5;
    y_offset_max_ = 0.05;
    z_offset_max_ = 0;
    yaw_offset_max_ = 0.5;
    pitch_offset_max_ = 0.5;
    roll_offset_max_ = 0.5;
    standing_target_filter_param_ = 0.01;
    time_sway_yaw_period_ = 4;
    time_sway_pitch_period_ = 4;
    time_sway_roll_period_ = 4;
    time_sway_crouch_period_ = 4;
    sway_yaw_max_ = 0.25;
    sway_pitch_max_ = 0.15;
    sway_roll_max_ = 0.3;
    sway_crouch_max_ = 0;
    sway_crouch_min_ = -0.2;
    vel_x_filter_param_ = 0.01;
    vel_y_filter_param_ = 0.01;
    turn_rps_filter_param_ = 0.01;
    vel_x_des_base_ = 0;
    vel_y_des_base_ = 0;
    turn_rps_base_ = 0;
    vel_x_des_inc_ = 0;
    vel_y_des_inc_ = 0;
    turn_rps_inc_ = 0;
    vel_x_max_ = 0.1;
    vel_y_max_ = 0.1;
    turn_rps_max_ = 0.1;
    kp_hiproll_stand_base_ = 500;
    kp_hipyaw_stand_base_ = 300;
    kp_hippitch_stand_base_ = 300;
    kp_knee_stand_base_ = 800;
    kp_toe_stand_base_ = 200;
    kp_shoulderroll_stand_base_ = 100;
    kp_shoulderpitch_stand_base_ = 100;
    kp_shoulderyaw_stand_base_ = 100;
    kp_elbow_stand_base_ = 100;
    kp_lateral_stand_base_ = 1.1;
    kd_lateral_stand_base_ = 0.06;
    kp_knee_comp_stand_base_ = 1000;
    kd_knee_comp_stand_base_ = 20;
    kp_hiproll_sw_base_ = 500;
    kp_hipyaw_sw_base_ = 800;
    kp_hippitch_sw_base_ = 500;
    kp_knee_sw_base_ = 1000;
    kp_toe_sw_base_ = 200;
    kp_hiproll_st_base_ = 800;
    kp_hipyaw_st_base_ = 800;
    kp_hippitch_st_base_ = 800;
    kp_knee_st_base_ = 1000;
    kp_shoulderroll_base_ = 100;
    kp_shoulderpitch_base_ = 100;
    kp_shoulderyaw_base_ = 100;
    kp_elbow_base_ = 100;
    // Stance toe Kp is not applied in walking but is read by the gain initializer.
    kp_toe_st_base_ = kp_toe_sw_base_;
    x_offset_tuned_ = x_offset_base_;
    y_offset_tuned_ = y_offset_base_;
    z_offset_tuned_ = z_offset_base_;
    yaw_offset_tuned_ = yaw_offset_base_;
    pitch_offset_tuned_ = pitch_offset_base_;
    roll_offset_tuned_ = roll_offset_base_;
    set_initial_standing_gains();
    set_initial_walking_gains();
    path_to_gains_ = "";
    path_to_log_ = "";
    return true;
}

void AlipController::extract_observation(double &time_digit,
                                         Ref<Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
                                         Ref<Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all,
                                         Ref<Matrix<double, NUM_MOTORS, 1>> q_motors,
                                         Ref<Matrix<double, NUM_MOTORS, 1>> qdot_motors,
                                         Ref<Matrix<double, NUM_UNACT_JOINTS, 1>> q_joints,
                                         Ref<Matrix<double, NUM_UNACT_JOINTS, 1>> qdot_joints,
                                         const llapi_observation_t &observ,
                                         const llapi_limits_t *const lim) {
    time_digit = observ.time;
    Vector3d q_pos = Map<const Vector3d>(observ.base.translation);
    Vector3d qdot_pos = Map<const Vector3d>(observ.base.linear_velocity);
    q_joints = Map<const Matrix<double, constants::NUM_PASSIVE_JOINTS, 1>>(observ.joint.position);
    q_motors = Map<const Matrix<double, constants::NUM_ACTUATOR_JOINTS, 1>>(observ.motor.position);
    qdot_joints =
        Map<const Matrix<double, constants::NUM_PASSIVE_JOINTS, 1>>(observ.joint.velocity);
    qdot_motors =
        Map<const Matrix<double, constants::NUM_ACTUATOR_JOINTS, 1>>(observ.motor.velocity);
    Vector3d euler_ang_temp, euler_angvel_temp;
    Vector3d w_temp(observ.base.angular_velocity[0], observ.base.angular_velocity[1],
                    observ.base.angular_velocity[2]);
    Quaterniond quat_temp(observ.base.orientation.w, observ.base.orientation.x,
                          observ.base.orientation.y, observ.base.orientation.z);
    if (!quat_temp.coeffs().allFinite() || quat_temp.norm() < 1e-12 || !q_pos.allFinite() ||
        !qdot_pos.allFinite() || !w_temp.allFinite() || !q_motors.allFinite() ||
        !qdot_motors.allFinite() || !q_joints.allFinite() || !qdot_joints.allFinite() ||
        !std::isfinite(time_digit))
        throw std::invalid_argument("Non-finite observation or invalid quaternion");
    transform_utils::Quaternion_To_Euler_And_Rates(euler_ang_temp, euler_angvel_temp, w_temp,
                                                   quat_temp);
    Vector3d q_euler = euler_ang_temp;
    Vector3d qdot_euler = euler_angvel_temp;
    // LLAPI velocities are expressed in the body frame, including roll and pitch.
    qdot_pos = quat_temp.normalized().toRotationMatrix() * qdot_pos;
    Matrix<double, 6, 1> q_base, qdot_base;
    q_base << q_pos, q_euler;
    qdot_base << qdot_pos, qdot_euler;
    Matrix<double, constants::NUM_Q_LEG, 1> q_leg_left, q_leg_right, qdot_leg_left, qdot_leg_right;
    q_leg_left << q_motors[DigitMotors::LeftHipRoll], q_motors[DigitMotors::LeftHipYaw],
        q_motors[DigitMotors::LeftHipPitch], q_motors[DigitMotors::LeftKnee],
        q_joints[DigitJoints::LeftShin], q_joints[DigitJoints::LeftTarsus],
        q_joints[DigitJoints::LeftToePitch], q_joints[DigitJoints::LeftToeRoll];
    qdot_leg_left << qdot_motors[DigitMotors::LeftHipRoll], qdot_motors[DigitMotors::LeftHipYaw],
        qdot_motors[DigitMotors::LeftHipPitch], qdot_motors[DigitMotors::LeftKnee],
        qdot_joints[DigitJoints::LeftShin] /* R02 */, qdot_joints[DigitJoints::LeftTarsus],
        qdot_joints[DigitJoints::LeftToePitch], qdot_joints[DigitJoints::LeftToeRoll];
    q_leg_right << q_motors[DigitMotors::RightHipRoll], q_motors[DigitMotors::RightHipYaw],
        q_motors[DigitMotors::RightHipPitch], q_motors[DigitMotors::RightKnee],
        q_joints[DigitJoints::RightShin], q_joints[DigitJoints::RightTarsus],
        q_joints[DigitJoints::RightToePitch], q_joints[DigitJoints::RightToeRoll];
    qdot_leg_right << qdot_motors[DigitMotors::RightHipRoll], qdot_motors[DigitMotors::RightHipYaw],
        qdot_motors[DigitMotors::RightHipPitch], qdot_motors[DigitMotors::RightKnee],
        qdot_joints[DigitJoints::RightShin] /* R02 */, qdot_joints[DigitJoints::RightTarsus],
        qdot_joints[DigitJoints::RightToePitch], qdot_joints[DigitJoints::RightToeRoll];
    Matrix<double, constants::NUM_Q_ARM, 1> q_arm_left, q_arm_right, qdot_arm_left, qdot_arm_right;
    q_arm_left << q_motors[DigitMotors::LeftShoulderRoll], q_motors[DigitMotors::LeftShoulderPitch],
        q_motors[DigitMotors::LeftShoulderYaw], q_motors[DigitMotors::LeftElbow];
    qdot_arm_left << qdot_motors[DigitMotors::LeftShoulderRoll],
        qdot_motors[DigitMotors::LeftShoulderPitch], qdot_motors[DigitMotors::LeftShoulderYaw],
        qdot_motors[DigitMotors::LeftElbow];
    q_arm_right << q_motors[DigitMotors::RightShoulderRoll],
        q_motors[DigitMotors::RightShoulderPitch], q_motors[DigitMotors::RightShoulderYaw],
        q_motors[DigitMotors::RightElbow];
    qdot_arm_right << qdot_motors[DigitMotors::RightShoulderRoll],
        qdot_motors[DigitMotors::RightShoulderPitch], qdot_motors[DigitMotors::RightShoulderYaw],
        qdot_motors[DigitMotors::RightElbow];
    Matrix<double, 2 * constants::NUM_Q_LEG + 2 * constants::NUM_Q_ARM, 1> q_body, qdot_body;
    q_body << q_leg_left, q_arm_left, q_leg_right, q_arm_right;
    qdot_body << qdot_leg_left, qdot_arm_left, qdot_leg_right, qdot_arm_right;
    q_all << q_base, q_body;
    qdot_all << qdot_base, qdot_body;
    return;
}

void AlipController::compute_grf() {
    return;
}
void AlipController::ramp_torque(const double &t_ramp_period) {
    return;
}

void AlipController::saturate_torque_command(
    Ref<Matrix<double, NUM_MOTORS, 1>> motor_torque_command, const llapi_limits_t *const lim) {
    for (int i = 0; i < constants::NUM_ACTUATOR_JOINTS; i++) {
        double max_torque = lim->torque_limit[i];
        double min_torque = -max_torque;
        motor_torque_command[i] =
            std::min(std::max(motor_torque_command[i], min_torque), max_torque);
    }
    return;
}

void AlipController::walking_check_stance_switch(
    const double time_system, const Ref<const Matrix<double, NUM_UNACT_JOINTS, 1>> q_joints) {
    (void)q_joints;
#if DIGITRL_ENABLE_TIME_ONLY_STANCE
    if (!std::isfinite(time_system) || !std::isfinite(time_step_start_) ||
        !std::isfinite(time_step_period_) || time_step_period_ <= 0.0) {
        throw std::runtime_error("Invalid time or period in simulation-only stance scheduler");
    }
    if (stance_leg_ != -1 && stance_leg_ != 1) {
        throw std::runtime_error("Invalid stance leg in simulation-only stance scheduler");
    }
    if (time_system < time_step_start_) {
        throw std::runtime_error(
            "Simulation time moved backwards; create/reinitialize the controller");
    }
    // Only mark the event. walking_update_variables_at_impact changes the leg
    // and the epoch. No early contacts and no multiple-step catch-up are used.
    if (time_system - time_step_start_ >= walking_step_duration()) {
        stance_switch_ = true;
    }
#else
    throw std::runtime_error("Original walking_check_stance_switch source is missing. "
                             "Time-only simulation policy is disabled; explicitly enable "
                             "DIGITRL_ENABLE_TIME_ONLY_STANCE for simulation experiments only.");
#endif
}

void AlipController::print_walking_gains() {
    std::cout << "\n----- WALKING GAINS (RECOVERY DIAGNOSTIC) -----\n"
              << "swing hip roll/yaw/pitch/knee/toe: " << kp_hiproll_sw_tuned_ << ", "
              << kp_hipyaw_sw_tuned_ << ", " << kp_hippitch_sw_tuned_ << ", " << kp_knee_sw_tuned_
              << ", " << kp_toe_sw_tuned_ << "\n"
              << "stance hip roll/yaw/pitch/knee/toe: " << kp_hiproll_st_tuned_ << ", "
              << kp_hipyaw_st_tuned_ << ", " << kp_hippitch_st_tuned_ << ", " << kp_knee_st_tuned_
              << ", " << kp_toe_st_tuned_ << "\n"
              << "shoulder roll/pitch/yaw/elbow: " << kp_shoulderroll_tuned_ << ", "
              << kp_shoulderpitch_tuned_ << ", " << kp_shoulderyaw_tuned_ << ", " << kp_elbow_tuned_
              << "\n";
}

void AlipController::walking_constructor() {
    throw std::logic_error("walking_constructor is unsupported");
}
void AlipController::torque_compensation() {
    throw std::logic_error("torque_compensation is unsupported");
}

void AlipController::compute_ground_reaction_force() {
    compute_grf();
}
