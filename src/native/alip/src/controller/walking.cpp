#include "alip_controller.hpp"
#include "alip_mpc.hpp"
#include <algorithm>
#include <cassert>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Eigen;

void AlipController::walking_initialize(
    const double &time_system, const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all) {
    first_step_ = true;
    mpc_phase_ = -1;
    mpc_stance_ = 0;
    mpc_updates_ = 0;
    stance_switch_ = false;
    stance_leg_ = -1;
    time_step_start_ = time_system;
    Vector3d p_left_toe_world, p_right_toe_world;
    gen::kin::p_toe_pitch_joint_left(p_left_toe_world, q_all);
    gen::kin::p_toe_pitch_joint_right(p_right_toe_world, q_all);
    Vector3d L_left_toe_obs_world, L_right_toe_obs_world;
    gen::kin::L_world_about_point(L_left_toe_obs_world, q_all, qdot_all, p_left_toe_world);
    gen::kin::L_world_about_point(L_right_toe_obs_world, q_all, qdot_all, p_right_toe_world);
    assert(stance_leg_ == -1);
    idx_q_st_hiproll_ = DIGIT_Q_COORD::qleftHipRoll;
    idx_q_st_hipyaw_ = DIGIT_Q_COORD::qleftHipYaw;
    idx_q_st_hippitch_ = DIGIT_Q_COORD::qleftHipPitch;
    idx_q_st_knee_ = DIGIT_Q_COORD::qleftKnee;
    idx_q_st_KneeToShin_ = DIGIT_Q_COORD::qleftKneeToShin;
    idx_q_st_ShinToTarsus_ = DIGIT_Q_COORD::qleftShinToTarsus;
    idx_q_sw_hiproll_ = DIGIT_Q_COORD::qrightHipRoll;
    idx_q_sw_hipyaw_ = DIGIT_Q_COORD::qrightHipYaw;
    idx_q_sw_hippitch_ = DIGIT_Q_COORD::qrightHipPitch;
    idx_q_sw_knee_ = DIGIT_Q_COORD::qrightKnee;
    idx_q_sw_KneeToShin_ = DIGIT_Q_COORD::qrightKneeToShin;
    idx_q_sw_ShinToTarsus_ = DIGIT_Q_COORD::qrightShinToTarsus;
    idx_m_st_hiproll_ = DigitMotors::LeftHipRoll;
    idx_m_st_hipyaw_ = DigitMotors::LeftHipYaw;
    idx_m_st_hippitch_ = DigitMotors::LeftHipPitch;
    idx_m_st_knee_ = DigitMotors::LeftKnee;
    idx_m_sw_hiproll_ = DigitMotors::RightHipRoll;
    idx_m_sw_hipyaw_ = DigitMotors::RightHipYaw;
    idx_m_sw_hippitch_ = DigitMotors::RightHipPitch;
    idx_m_sw_knee_ = DigitMotors::RightKnee;
    target_heading_ = q_all(DIGIT_Q_COORD::qbase_yaw);
    transform_utils::Wrap_To_Pi(st_heading_bos_, q_all(DIGIT_Q_COORD::qbase_yaw) -
                                                     q_all(DIGIT_Q_COORD::qleftHipYaw));
    st_heading_bos_mat_ << st_heading_bos_;
    transform_utils::Euler_Yaw_Angle_To_Rotation_Matrix(Rz_st_heading_bos_, st_heading_bos_);
    p_sw_wrt_st_toe_bos_aligned_ =
        Rz_st_heading_bos_.transpose() * (p_right_toe_world - p_left_toe_world);
    Vector3d p_com_world;
    gen::kin::p_COM(p_com_world, q_all);
    p_com_wrt_st_bos_aligned_ = Rz_st_heading_bos_.transpose() * (p_com_world - p_left_toe_world);
    L_left_toe_obs_aligned_ = Rz_st_heading_bos_.transpose() * L_left_toe_obs_world;
    L_right_toe_obs_aligned_ = Rz_st_heading_bos_.transpose() * L_right_toe_obs_world;
    Lx_st_kf_aligned_ = L_left_toe_obs_aligned_[0];
    Ly_st_kf_aligned_ = L_left_toe_obs_aligned_[1];
    cov_Lx_st_kf_aligned_ = 0.25;
    cov_Ly_st_kf_aligned_ = 0.25;
    q_motors_min_ << degToRad(-60), degToRad(-40), degToRad(-60), degToRad(-71), degToRad(-55.4),
        degToRad(-52.3), degToRad(-60), degToRad(-40), degToRad(-90), degToRad(-50),
        degToRad(-55.4), degToRad(-52.3), degToRad(-75), degToRad(-145), degToRad(-100),
        degToRad(-77.5), degToRad(-75), degToRad(-145), degToRad(-100), degToRad(-77.5);
    q_motors_max_ << degToRad(60), degToRad(40), degToRad(90), degToRad(50), degToRad(51.3),
        degToRad(72.45), degToRad(60), degToRad(40), degToRad(60), degToRad(71), degToRad(51.3),
        degToRad(72.45), degToRad(75), degToRad(145), degToRad(100), degToRad(77.5), degToRad(75),
        degToRad(145), degToRad(100), degToRad(77.5);
    return;
}

void AlipController::walking_update_variables_at_impact(
    const double &time_system, const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all) {
    first_step_ = false;
    stance_leg_ = -1.0 * stance_leg_;
    time_step_start_ = time_system;
    transform_utils::Wrap_To_Pi(target_heading_,
                                target_heading_ + turn_rps_tuned_ * time_step_period_);
    Vector3d p_left_toe_world, p_right_toe_world, p_com_world;
    if (stance_leg_ == -1) {
        transform_utils::Wrap_To_Pi(st_heading_bos_, q_all(DIGIT_Q_COORD::qbase_yaw) -
                                                         q_all(DIGIT_Q_COORD::qleftHipYaw));
        st_heading_bos_mat_ << st_heading_bos_;
        transform_utils::Euler_Yaw_Angle_To_Rotation_Matrix(Rz_st_heading_bos_, st_heading_bos_);
        gen::kin::p_toe_pitch_joint_left(p_left_toe_world, q_all);
        gen::kin::p_toe_pitch_joint_right(p_right_toe_world, q_all);
        p_sw_wrt_st_toe_bos_aligned_ =
            Rz_st_heading_bos_.transpose() * (p_right_toe_world - p_left_toe_world);
        gen::kin::p_COM(p_com_world, q_all);
        p_com_wrt_st_bos_aligned_ =
            Rz_st_heading_bos_.transpose() * (p_com_world - p_left_toe_world);
        Lx_st_kf_aligned_ = L_left_toe_obs_aligned_[0];
        Ly_st_kf_aligned_ = L_left_toe_obs_aligned_[1];
        cov_Lx_st_kf_aligned_ = 0.25;
        cov_Ly_st_kf_aligned_ = 0.25;
        idx_q_st_hiproll_ = DIGIT_Q_COORD::qleftHipRoll;
        idx_q_st_hipyaw_ = DIGIT_Q_COORD::qleftHipYaw;
        idx_q_st_hippitch_ = DIGIT_Q_COORD::qleftHipPitch;
        idx_q_st_knee_ = DIGIT_Q_COORD::qleftKnee;
        idx_q_st_KneeToShin_ = DIGIT_Q_COORD::qleftKneeToShin;
        idx_q_st_ShinToTarsus_ = DIGIT_Q_COORD::qleftShinToTarsus;
        idx_q_sw_hiproll_ = DIGIT_Q_COORD::qrightHipRoll;
        idx_q_sw_hipyaw_ = DIGIT_Q_COORD::qrightHipYaw;
        idx_q_sw_hippitch_ = DIGIT_Q_COORD::qrightHipPitch;
        idx_q_sw_knee_ = DIGIT_Q_COORD::qrightKnee;
        idx_q_sw_KneeToShin_ = DIGIT_Q_COORD::qrightKneeToShin;
        idx_q_sw_ShinToTarsus_ = DIGIT_Q_COORD::qrightShinToTarsus;
        idx_m_st_hiproll_ = DigitMotors::LeftHipRoll;
        idx_m_st_hipyaw_ = DigitMotors::LeftHipYaw;
        idx_m_st_hippitch_ = DigitMotors::LeftHipPitch;
        idx_m_st_knee_ = DigitMotors::LeftKnee;
        idx_m_sw_hiproll_ = DigitMotors::RightHipRoll;
        idx_m_sw_hipyaw_ = DigitMotors::RightHipYaw;
        idx_m_sw_hippitch_ = DigitMotors::RightHipPitch;
        idx_m_sw_knee_ = DigitMotors::RightKnee;
    } else {
        transform_utils::Wrap_To_Pi(st_heading_bos_, q_all(DIGIT_Q_COORD::qbase_yaw) -
                                                         q_all(DIGIT_Q_COORD::qrightHipYaw));
        st_heading_bos_mat_ << st_heading_bos_;
        transform_utils::Euler_Yaw_Angle_To_Rotation_Matrix(Rz_st_heading_bos_, st_heading_bos_);
        gen::kin::p_toe_pitch_joint_left(p_left_toe_world, q_all);
        gen::kin::p_toe_pitch_joint_right(p_right_toe_world, q_all);
        p_sw_wrt_st_toe_bos_aligned_ =
            Rz_st_heading_bos_.transpose() * (p_left_toe_world - p_right_toe_world);
        gen::kin::p_COM(p_com_world, q_all);
        p_com_wrt_st_bos_aligned_ =
            Rz_st_heading_bos_.transpose() * (p_com_world - p_right_toe_world);
        Lx_st_kf_aligned_ = L_right_toe_obs_aligned_[0];
        Ly_st_kf_aligned_ = L_right_toe_obs_aligned_[1];
        cov_Lx_st_kf_aligned_ = 0.25;
        cov_Ly_st_kf_aligned_ = 0.25;
        idx_q_st_hiproll_ = DIGIT_Q_COORD::qrightHipRoll;
        idx_q_st_hipyaw_ = DIGIT_Q_COORD::qrightHipYaw;
        idx_q_st_hippitch_ = DIGIT_Q_COORD::qrightHipPitch;
        idx_q_st_knee_ = DIGIT_Q_COORD::qrightKnee;
        idx_q_st_KneeToShin_ = DIGIT_Q_COORD::qrightKneeToShin;
        idx_q_st_ShinToTarsus_ = DIGIT_Q_COORD::qrightShinToTarsus;
        idx_q_sw_hiproll_ = DIGIT_Q_COORD::qleftHipRoll;
        idx_q_sw_hipyaw_ = DIGIT_Q_COORD::qleftHipYaw;
        idx_q_sw_hippitch_ = DIGIT_Q_COORD::qleftHipPitch;
        idx_q_sw_knee_ = DIGIT_Q_COORD::qleftKnee;
        idx_q_sw_KneeToShin_ = DIGIT_Q_COORD::qleftKneeToShin;
        idx_q_sw_ShinToTarsus_ = DIGIT_Q_COORD::qleftShinToTarsus;
        idx_m_st_hiproll_ = DigitMotors::RightHipRoll;
        idx_m_st_hipyaw_ = DigitMotors::RightHipYaw;
        idx_m_st_hippitch_ = DigitMotors::RightHipPitch;
        idx_m_st_knee_ = DigitMotors::RightKnee;
        idx_m_sw_hiproll_ = DigitMotors::LeftHipRoll;
        idx_m_sw_hipyaw_ = DigitMotors::LeftHipYaw;
        idx_m_sw_hippitch_ = DigitMotors::LeftHipPitch;
        idx_m_sw_knee_ = DigitMotors::LeftKnee;
    }
    return;
}

void AlipController::walking_update_variables_each_loop(
    double &kx_world, double &ky_world, double &s_time, double &sdot_time,
    Ref<Vector3d> p_st_toe_aligned, Ref<Vector3d> p_sw_toe_aligned,
    Ref<Vector3d> p_com_wrt_st_aligned, Ref<Vector3d> v_com_aligned, Ref<Vector3d> L_st_obs_aligned,
    Ref<Vector3d> L_sw_obs_aligned, Ref<Vector4d> y_vc_walk_flat, Ref<Vector4d> ydot_vc_walk_flat,
    const double &time_system, const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all) {
    Vector3d k_normal_body(kx_body_, ky_body_, -1);
    Vector3d k_normal_world = Rz_st_heading_bos_ * k_normal_body;
    kx_world = k_normal_world(0);
    ky_world = k_normal_world(1);
    s_time = (time_system - time_step_start_) / walking_step_duration();
    sdot_time = 1.0 / walking_step_duration();
    Vector3d p_left_toe_world, p_right_toe_world;
    gen::kin::p_toe_pitch_joint_left(p_left_toe_world, q_all);
    gen::kin::p_toe_pitch_joint_right(p_right_toe_world, q_all);
    Vector3d p_left_toe_aligned = Rz_st_heading_bos_.transpose() * p_left_toe_world;
    Vector3d p_right_toe_aligned = Rz_st_heading_bos_.transpose() * p_right_toe_world;
    Vector3d p_com_world, v_com_world;
    gen::kin::p_COM(p_com_world, q_all);
    Vector3d p_com_wrt_left_toe_aligned =
        Rz_st_heading_bos_.transpose() * (p_com_world - p_left_toe_world);
    Vector3d p_com_wrt_right_toe_aligned =
        Rz_st_heading_bos_.transpose() * (p_com_world - p_right_toe_world);
    gen::kin::v_COM(v_com_world, q_all, qdot_all);
    v_com_aligned = Rz_st_heading_bos_.transpose() * v_com_world;
    Vector3d L_left_toe_obs_world, L_right_toe_obs_world;
    gen::kin::L_world_about_point(L_left_toe_obs_world, q_all, qdot_all, p_left_toe_world);
    gen::kin::L_world_about_point(L_right_toe_obs_world, q_all, qdot_all, p_right_toe_world);
    L_left_toe_obs_aligned_ = Rz_st_heading_bos_.transpose() * L_left_toe_obs_world;
    L_right_toe_obs_aligned_ = Rz_st_heading_bos_.transpose() * L_right_toe_obs_world;
    if (stance_leg_ == -1) {
        p_st_toe_aligned = p_left_toe_aligned;
        p_sw_toe_aligned = p_right_toe_aligned;
        p_com_wrt_st_aligned = p_com_wrt_left_toe_aligned;
        L_st_obs_aligned = L_left_toe_obs_aligned_;
        L_sw_obs_aligned = L_right_toe_obs_aligned_;
        gen::kin::y_vc_walk_flat_LS(y_vc_walk_flat, q_all, st_heading_bos_mat_);
    } else {
        p_st_toe_aligned = p_right_toe_aligned;
        p_sw_toe_aligned = p_left_toe_aligned;
        p_com_wrt_st_aligned = p_com_wrt_right_toe_aligned;
        L_st_obs_aligned = L_right_toe_obs_aligned_;
        L_sw_obs_aligned = L_left_toe_obs_aligned_;
        gen::kin::y_vc_walk_flat_RS(y_vc_walk_flat, q_all, st_heading_bos_mat_);
    }
    // Heading is fixed within the step.
    Matrix<double, 4, constants::NUM_Q_ALL> Jy_observation;
    if (stance_leg_ == -1) {
        gen::kin::Jy_vc_walk_flat_LS(Jy_observation.reshaped(4 * constants::NUM_Q_ALL, 1), q_all,
                                     st_heading_bos_mat_);
    } else {
        gen::kin::Jy_vc_walk_flat_RS(Jy_observation.reshaped(4 * constants::NUM_Q_ALL, 1), q_all,
                                     st_heading_bos_mat_);
    }
    ydot_vc_walk_flat = Jy_observation * qdot_all;
    return;
}

void AlipController::walking_kalman_filter_angular_momentum(
    const Ref<const Vector3d> p_com_wrt_st_aligned, const Ref<const Vector3d> L_st_obs_aligned) {
    // Pass through the measured state.
    Lx_st_kf_aligned_ = L_st_obs_aligned(0);
    Ly_st_kf_aligned_ = L_st_obs_aligned(1);
    return;
}

void AlipController::walking_filter_targets() {
    double p_vx = vel_x_filter_param_;
    double p_vy = vel_y_filter_param_;
    double p_turn_rps = turn_rps_filter_param_;
    vel_x_des_filtered_ = (1 - p_vx) * vel_x_des_filtered_ + p_vx * vel_x_des_tuned_;
    vel_y_des_filtered_ = (1 - p_vy) * vel_y_des_filtered_ + p_vy * vel_y_des_tuned_;
    turn_rps_filtered_ = (1 - p_turn_rps) * turn_rps_filtered_ + p_turn_rps * turn_rps_tuned_;
    return;
}

Vector2d Footstep::mpc() const {
    const double omega = std::sqrt(9.81 / height_m);
    const double half = std::tanh(omega * period_s / 2);
    const double x_end = command(0) * half / omega;
    Vector2d foot;
    foot(0) = digit_mpc::solve_axis(
        Vector2d(position(0), velocity(0)), height_m, period_s, Vector3d::Constant(x_end),
        Vector3d::Constant(command(0)), Vector3d::Constant(2 * x_end), Vector3d::Constant(-0.7),
        Vector3d::Constant(0.7))(0);

    Vector3d y_targets, vy_targets, steps, lower, upper;
    for (int k = 0; k < 3; ++k) {
        const int next_stance = (k % 2 == 0) ? -stance : stance;
        y_targets(k) = next_stance * width_m / 2;
        vy_targets(k) = command(1) + y_targets(k) * omega * half;
        steps(k) = -next_stance * width_m;
        lower(k) = next_stance == 1 ? -0.6 : 0.1;
        upper(k) = next_stance == 1 ? -0.1 : 0.6;
    }
    foot(1) = digit_mpc::solve_axis(Vector2d(position(1), velocity(1)), height_m, period_s,
                                    y_targets, vy_targets, steps, lower, upper)(0);
    return foot;
}

void AlipController::walking_compute_1_step_foot_placement(
    Ref<Vector4d> y_virt_fp_des, Ref<Vector4d> ydot_virt_fp_des, const double &s_time,
    const double &sdot_time, const double &kx_world, const double &ky_world,
    const Ref<const Vector3d> p_com_wrt_st_aligned) {
    if (!std::isfinite(mass_) || mass_ <= 0 || !std::isfinite(zH_) || zH_ <= 0 ||
        !std::isfinite(time_step_period_) || time_step_period_ <= 0 ||
        !std::isfinite(s_clearance_) || s_clearance_ <= 0 || s_clearance_ >= 1 ||
        !std::isfinite(s_time) || s_time < 0 || s_time > 1 || !std::isfinite(sdot_time) ||
        !std::isfinite(kx_world) || !std::isfinite(ky_world) || !p_com_wrt_st_aligned.allFinite() ||
        (stance_leg_ != -1 && stance_leg_ != 1))
        throw std::invalid_argument("Invalid ALIP mass, height, period, phase, or clearance");
    double lip_constant = sqrt(9.81 / zH_);
    // Predict the current shortened step, then plan the next full-duration step.
    double T_r = (1 - s_time) * walking_step_duration();
    Vector3d vel_des_target(vel_x_des_filtered_, vel_y_des_filtered_, 0);
    Vector3d vel_des_st = vel_des_target;
    if (world_velocity_commands_)
        vel_des_st = Rz_st_heading_bos_.transpose() * vel_des_target;
    double Lx_des, Ly_des;
    double xc = p_com_wrt_st_aligned(0);
    double yc = p_com_wrt_st_aligned(1);
    if (stance_leg_ == -1) {
        Lx_des = (-mass_ * zH_ * vel_des_st(1)) -
                 0.5 * mass_ * zH_ * step_width_ *
                     ((lip_constant * sinh(lip_constant * time_step_period_)) /
                      (1 + cosh(lip_constant * time_step_period_)));
    } else {
        Lx_des = (-mass_ * zH_ * vel_des_st(1)) +
                 0.5 * mass_ * zH_ * step_width_ *
                     ((lip_constant * sinh(lip_constant * time_step_period_)) /
                      (1 + cosh(lip_constant * time_step_period_)));
    }
    Ly_des = mass_ * zH_ * vel_des_st(0);
    double xc_eos_est = cosh(lip_constant * T_r) * xc + (1 / (mass_ * zH_ * lip_constant)) *
                                                            sinh(lip_constant * T_r) *
                                                            Ly_st_kf_aligned_;
    double yc_eos_est = cosh(lip_constant * T_r) * yc - (1 / (mass_ * zH_ * lip_constant)) *
                                                            sinh(lip_constant * T_r) *
                                                            Lx_st_kf_aligned_;
    double Lx_eos_est = -1 * mass_ * zH_ * lip_constant * sinh(lip_constant * T_r) * yc +
                        cosh(lip_constant * T_r) * Lx_st_kf_aligned_;
    double Ly_eos_est = mass_ * zH_ * lip_constant * sinh(lip_constant * T_r) * xc +
                        cosh(lip_constant * T_r) * Ly_st_kf_aligned_;
    double p_com_wrt_sw_eos_x =
        (Ly_des - cosh(lip_constant * time_step_period_) * Ly_eos_est) /
        (mass_ * zH_ * lip_constant * sinh(lip_constant * time_step_period_));
    double p_com_wrt_sw_eos_y =
        -(Lx_des - cosh(lip_constant * time_step_period_) * Lx_eos_est) /
        (mass_ * zH_ * lip_constant * sinh(lip_constant * time_step_period_));
    Vector3d p_sw_wrt_st_des(xc_eos_est - p_com_wrt_sw_eos_x, yc_eos_est - p_com_wrt_sw_eos_y, 0);
    if (enable_mpc_) {
        // Replan at 50 Hz and at stance switches; use the existing swing curve and IK.
        if (mpc_stance_ != stance_leg_ || mpc_phase_ < 0 ||
            (s_time - mpc_phase_) * walking_step_duration() >= 0.02 - 1e-9) {
            const Footstep step{stance_leg_, s_time, T_r, time_step_period_, zH_, step_width_,
                                vel_des_st.head<2>(), Vector2d(xc_eos_est, yc_eos_est),
                                Vector2d(Ly_eos_est, -Lx_eos_est) / (mass_ * zH_)};
            mpc_foot_ = foot_planner_ ? foot_planner_(step) : step.mpc();
            mpc_phase_ = s_time;
            mpc_stance_ = stance_leg_;
            ++mpc_updates_;
        }
        p_sw_wrt_st_des.head<2>() = mpc_foot_;
    }
    double max_x_step = 0.7;
    p_sw_wrt_st_des(0) = std::max(std::min(p_sw_wrt_st_des(0), max_x_step), -max_x_step);
    double max_y_step = 0.6;
    double min_y_step = 0.10;
    if (!enable_mpc_ && capture_min_width_m_ > 0.0) {
        // Keep the periodic orbit. For lateral impact velocity error, replace the
        // one-step gain coth(omega T)/omega with the capture-point gain 1/omega.
        const double v_impact = -Lx_eos_est / (mass_ * zH_);
        const double omega_t = lip_constant * time_step_period_;
        const double nominal =
            vel_des_st(1) + stance_leg_ * 0.5 * step_width_ * lip_constant * std::tanh(omega_t / 2);
        const double excess = (1 / std::tanh(omega_t) - 1) / lip_constant;
        p_sw_wrt_st_des(1) -= excess * (v_impact - nominal);
        min_y_step = capture_min_width_m_;
        max_y_step = capture_max_width_m_;
    }
    raw_width_m_ = stance_leg_ * p_sw_wrt_st_des(1);
    p_sw_wrt_st_des(1) =
        stance_leg_ * std::max(std::min(std::abs(p_sw_wrt_st_des(1)), max_y_step), min_y_step);
    planned_width_m_ = stance_leg_ * p_sw_wrt_st_des(1);
    Vector3d p_sw_wrt_st_des_aligned = p_sw_wrt_st_des;
    double p_sw_wrt_st_des_x_aligned = p_sw_wrt_st_des_aligned(0);
    double p_sw_wrt_st_des_y_aligned = p_sw_wrt_st_des_aligned(1);
    y_virt_fp_des(0) =
        0.5 * (p_sw_wrt_st_toe_bos_aligned_(0) - p_sw_wrt_st_des_x_aligned) * cos(M_PI * s_time) +
        0.5 * (p_sw_wrt_st_toe_bos_aligned_(0) + p_sw_wrt_st_des_x_aligned);
    ydot_virt_fp_des(0) = -0.5 * M_PI * sdot_time *
                          (p_sw_wrt_st_toe_bos_aligned_(0) - p_sw_wrt_st_des_x_aligned) *
                          sin(M_PI * s_time);
    y_virt_fp_des(1) =
        0.5 * (p_sw_wrt_st_toe_bos_aligned_(1) - p_sw_wrt_st_des_y_aligned) * cos(M_PI * s_time) +
        0.5 * (p_sw_wrt_st_toe_bos_aligned_(1) + p_sw_wrt_st_des_y_aligned);
    ydot_virt_fp_des(1) = -0.5 * M_PI * sdot_time *
                          (p_sw_wrt_st_toe_bos_aligned_(1) - p_sw_wrt_st_des_y_aligned) *
                          sin(M_PI * s_time);
    const double clearance = z_clearance_ * (first_step_ ? first_step_scale_ : 1.0);
    double para_a2 = clearance / (s_clearance_ - 1) -
                     (clearance - p_sw_wrt_st_toe_bos_aligned_(2) +
                      kx_world * p_sw_wrt_st_des_x_aligned + ky_world * p_sw_wrt_st_des_y_aligned) /
                         s_clearance_;
    double para_a1 = -(clearance - p_sw_wrt_st_toe_bos_aligned_(2) +
                       kx_world * p_sw_wrt_st_des_x_aligned + ky_world * p_sw_wrt_st_des_y_aligned +
                       p_sw_wrt_st_toe_bos_aligned_(2) * s_clearance_ * s_clearance_ -
                       kx_world * s_clearance_ * s_clearance_ * p_sw_wrt_st_des_x_aligned -
                       ky_world * s_clearance_ * s_clearance_ * p_sw_wrt_st_des_y_aligned) /
                     (s_clearance_ * (s_clearance_ - 1));
    double para_a0 = p_sw_wrt_st_toe_bos_aligned_(2);
    y_virt_fp_des(2) = para_a2 * s_time * s_time + para_a1 * s_time + para_a0;
    ydot_virt_fp_des(2) = (2 * s_time * para_a2 + para_a1) * sdot_time;
    y_virt_fp_des(3) = zH_;
    ydot_virt_fp_des(3) = height_rate_m_s_;
    return;
}

// Always evaluate/factor the final Jacobian, including zero-update convergence.
bool AlipController::walking_compute_ik(
    Ref<Matrix<double, constants::NUM_Q_ALL, 1>> q_all_des,
    Ref<Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all_des, const double &kx_world,
    const double &ky_world, const Ref<const Matrix<double, 1, 1>> st_heading_mat,
    const Ref<const Vector4d> y_vc_walk_flat_ik_des,
    const Ref<const Vector4d> ydot_vc_walk_flat_ik_des,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all) {
    // Flat-output kinematics do not use the terrain parameters directly.
    (void)kx_world;
    (void)ky_world;
    walking_position_failed_ = false;
    walking_ik_failure_.clear();
    q_all_des = q_all;
    qdot_all_des.setZero();
    if (!q_all.allFinite() || !qdot_all.allFinite() || !st_heading_mat.allFinite() ||
        !y_vc_walk_flat_ik_des.allFinite() || !ydot_vc_walk_flat_ik_des.allFinite() ||
        max_iter_ik_ < 1 || !std::isfinite(tol_ik_) || tol_ik_ <= 0.0 ||
        !std::isfinite(ik_threshold_) || ik_threshold_ < 0.0 || !std::isfinite(scale_delta_ik_) ||
        scale_delta_ik_ <= 0.0 || (stance_leg_ != -1 && stance_leg_ != 1)) {
        return false;
    }
    const std::vector<int> q_ik_indices{idx_q_sw_hiproll_, idx_q_sw_hippitch_, idx_q_sw_knee_,
                                        idx_q_st_knee_};
    Vector4d q_ik_lim_min(q_motors_min_(idx_m_sw_hiproll_), q_motors_min_(idx_m_sw_hippitch_),
                          q_motors_min_(idx_m_sw_knee_), q_motors_min_(idx_m_st_knee_));
    Vector4d q_ik_lim_max(q_motors_max_(idx_m_sw_hiproll_), q_motors_max_(idx_m_sw_hippitch_),
                          q_motors_max_(idx_m_sw_knee_), q_motors_max_(idx_m_st_knee_));
    const double stance_pitch_reference = q_all(idx_q_st_hippitch_);
    const double coupling = 0.5;
    if (!q_ik_lim_min.allFinite() || !q_ik_lim_max.allFinite() ||
        (q_ik_lim_min.array() > q_ik_lim_max.array()).any()) {
        return false;
    }
    q_all_des(idx_q_st_KneeToShin_) = 0;
    q_all_des(idx_q_sw_KneeToShin_) = 0;
    Vector4d y_vc_walk_flat_ik, error, delta;
    Matrix<double, 4, constants::NUM_Q_ALL> J;
    Matrix4d Jred;
    ColPivHouseholderQR<Matrix4d> qr;
    bool converged = false;
    // At most max_iter_ik_ updates, plus one final residual evaluation.
    for (int iter = 0; iter <= max_iter_ik_; ++iter) {
        q_all_des(idx_q_st_ShinToTarsus_) = -q_all_des(idx_q_st_knee_);
        q_all_des(idx_q_sw_ShinToTarsus_) = -q_all_des(idx_q_sw_knee_);
        q_all_des(idx_q_st_hippitch_) =
            stance_pitch_reference + coupling * (q_all_des(idx_q_st_knee_) - q_all(idx_q_st_knee_));
        if (stance_leg_ == -1) {
            gen::kin::y_vc_walk_flat_LS(y_vc_walk_flat_ik, q_all_des, st_heading_mat);
            gen::kin::Jy_vc_walk_flat_LS(J.reshaped(4 * constants::NUM_Q_ALL, 1), q_all_des,
                                         st_heading_mat);
        } else {
            gen::kin::y_vc_walk_flat_RS(y_vc_walk_flat_ik, q_all_des, st_heading_mat);
            gen::kin::Jy_vc_walk_flat_RS(J.reshaped(4 * constants::NUM_Q_ALL, 1), q_all_des,
                                         st_heading_mat);
        }
        error = y_vc_walk_flat_ik - y_vc_walk_flat_ik_des;
        if (!error.allFinite() || !J.allFinite()) {
            return false;
        }
        Jred = J(all, q_ik_indices);
        Jred.col(2) = J.col(idx_q_sw_knee_) - J.col(idx_q_sw_ShinToTarsus_);
        Jred.col(3) = J.col(idx_q_st_knee_) - J.col(idx_q_st_ShinToTarsus_);
        Jred.col(3) = Jred.col(3) + coupling * J.col(idx_q_st_hippitch_);
        qr = Jred.colPivHouseholderQr();
        qr.setThreshold(ik_threshold_);
        // A low numerical rank at an intermediate pose does not make the target
        // unreachable. Take a bounded damped step and re-evaluate the real task.
        const double damping = ik_threshold_ * qr.maxPivot();
        if (error.cwiseAbs().maxCoeff() < tol_ik_) {
            // Do not silently accept an out-of-limit initial guess.
            bool within_limits = true;
            for (int j = 0; j < 4; ++j) {
                const double angle = q_all_des(q_ik_indices[j]);
                within_limits =
                    within_limits && angle >= q_ik_lim_min[j] && angle <= q_ik_lim_max[j];
            }
            if (within_limits) {
                converged = true;
                break;
            }
        }
        if (iter == max_iter_ik_) {
            break;
        }
        if (qr.rank() == 4) {
            delta = qr.solve(error);
        } else {
            const Matrix4d normal =
                Jred.transpose() * Jred + damping * damping * Matrix4d::Identity();
            delta = normal.ldlt().solve(Jred.transpose() * error);
        }
        if (!delta.allFinite()) {
            return false;
        }
        const double max_delta = delta.cwiseAbs().maxCoeff();
        if (max_delta > scale_delta_ik_) {
            delta = scale_delta_ik_ * (delta / max_delta);
        }
        q_all_des(q_ik_indices) -= delta;
        for (int j = 0; j < 4; ++j) {
            const int idx = q_ik_indices[j];
            q_all_des(idx) = std::max(std::min(q_all_des(idx), q_ik_lim_max[j]), q_ik_lim_min[j]);
        }
    }
    if (!converged) {
        std::ostringstream detail;
        detail << "position_not_converged; residual=" << error.cwiseAbs().maxCoeff()
               << "; rank=" << qr.rank() << "; target=" << y_vc_walk_flat_ik_des.transpose()
               << "; stance=" << stance_leg_ << "; active_limits=";
        const char *names[] = {"swing_hip_roll", "swing_hip_pitch", "swing_knee", "stance_knee"};
        for (int j = 0; j < 4; ++j) {
            const double angle = q_all_des(q_ik_indices[j]);
            if (angle == q_ik_lim_min[j])
                detail << names[j] << ":lower ";
            if (angle == q_ik_lim_max[j])
                detail << names[j] << ":upper ";
        }
        walking_position_failed_ = true;
        walking_ik_failure_ = detail.str();
        return false;
    }

    // R04 velocity repair: include the contribution of coordinates not solved by IK.
    // The stance hip-pitch relation is differentiated using the supplied current
    // state rates. The stance heading is held fixed over this step.
    Matrix<double, constants::NUM_Q_ALL, 1> fixed_rates = qdot_all;
    fixed_rates(q_ik_indices).setZero();
    fixed_rates(idx_q_st_KneeToShin_) = 0;
    fixed_rates(idx_q_sw_KneeToShin_) = 0;
    fixed_rates(idx_q_st_ShinToTarsus_) = 0;
    fixed_rates(idx_q_sw_ShinToTarsus_) = 0;
    fixed_rates(idx_q_st_hippitch_) =
        qdot_all(idx_q_st_hippitch_) - coupling * qdot_all(idx_q_st_knee_);
    const Vector4d rhs = ydot_vc_walk_flat_ik_des - J * fixed_rates;
    Vector4d solved_rates;
    if (qr.rank() == 4) {
        solved_rates = qr.solve(rhs);
    } else {
        // At the converged pose, use a rank-revealing minimum-norm solve.
        // The task residual below rejects unattainable velocity requests.
        solved_rates = Jred.jacobiSvd(ComputeFullU | ComputeFullV).solve(rhs);
    }
    if (!solved_rates.allFinite()) {
        return false;
    }
    qdot_all_des = fixed_rates;
    qdot_all_des(q_ik_indices) = solved_rates;
    qdot_all_des(idx_q_st_ShinToTarsus_) = -qdot_all_des(idx_q_st_knee_);
    qdot_all_des(idx_q_sw_ShinToTarsus_) = -qdot_all_des(idx_q_sw_knee_);
    qdot_all_des(idx_q_st_hippitch_) =
        fixed_rates(idx_q_st_hippitch_) + coupling * qdot_all_des(idx_q_st_knee_);
    const Vector4d velocity_residual = J * qdot_all_des - ydot_vc_walk_flat_ik_des;
    const double tolerance = 1e-8 * (1.0 + ydot_vc_walk_flat_ik_des.cwiseAbs().maxCoeff());
    if (!qdot_all_des.allFinite() || velocity_residual.cwiseAbs().maxCoeff() > tolerance) {
        walking_ik_failure_ = "velocity_residual; max_abs=" +
                              std::to_string(velocity_residual.cwiseAbs().maxCoeff());
        qdot_all_des.setZero();
        return false;
    }
    return true;
}

// Solve swing-foot position with three swing joints while holding the stance knee fixed.
bool AlipController::walking_solve_swing_rows(
    Ref<Matrix<double, 30, 1>> q_all_des, const Ref<const Matrix<double, 1, 1>> st_heading_mat,
    const Ref<const Vector4d> target, const Ref<const Matrix<double, 30, 1>> q_all) {
    const int joints[3] = {idx_q_sw_hiproll_, idx_q_sw_hippitch_, idx_q_sw_knee_};
    const int motors[3] = {idx_m_sw_hiproll_, idx_m_sw_hippitch_, idx_m_sw_knee_};
    q_all_des(idx_q_st_ShinToTarsus_) = -q_all_des(idx_q_st_knee_);
    q_all_des(idx_q_st_hippitch_) =
        q_all(idx_q_st_hippitch_) + 0.5 * (q_all_des(idx_q_st_knee_) - q_all(idx_q_st_knee_));
    Vector4d y;
    Matrix<double, 4, constants::NUM_Q_ALL> J;
    Matrix3d Jred;
    Vector3d error, delta;
    for (int iter = 0; iter <= max_iter_ik_; ++iter) {
        q_all_des(idx_q_sw_ShinToTarsus_) = -q_all_des(idx_q_sw_knee_);
        if (stance_leg_ == -1) {
            gen::kin::y_vc_walk_flat_LS(y, q_all_des, st_heading_mat);
            gen::kin::Jy_vc_walk_flat_LS(J.reshaped(4 * constants::NUM_Q_ALL, 1), q_all_des,
                                         st_heading_mat);
        } else {
            gen::kin::y_vc_walk_flat_RS(y, q_all_des, st_heading_mat);
            gen::kin::Jy_vc_walk_flat_RS(J.reshaped(4 * constants::NUM_Q_ALL, 1), q_all_des,
                                         st_heading_mat);
        }
        error = (y - target).head<3>();
        if (!error.allFinite() || !J.allFinite())
            return false;
        if (error.cwiseAbs().maxCoeff() < tol_ik_) {
            bool within_limits = true;
            for (int j = 0; j < 3; ++j)
                within_limits = within_limits && q_all_des(joints[j]) >= q_motors_min_(motors[j]) &&
                                q_all_des(joints[j]) <= q_motors_max_(motors[j]);
            if (within_limits)
                return true;
        }
        if (iter == max_iter_ik_)
            break;
        Jred.col(0) = J.col(joints[0]).head<3>();
        Jred.col(1) = J.col(joints[1]).head<3>();
        Jred.col(2) = (J.col(idx_q_sw_knee_) - J.col(idx_q_sw_ShinToTarsus_)).head<3>();
        ColPivHouseholderQR<Matrix3d> qr = Jred.colPivHouseholderQr();
        qr.setThreshold(ik_threshold_);
        if (qr.rank() == 3) {
            delta = qr.solve(error);
        } else {
            const double damping = ik_threshold_ * qr.maxPivot();
            const Matrix3d normal =
                Jred.transpose() * Jred + damping * damping * Matrix3d::Identity();
            delta = normal.ldlt().solve(Jred.transpose() * error);
        }
        if (!delta.allFinite())
            return false;
        const double max_delta = delta.cwiseAbs().maxCoeff();
        if (max_delta > scale_delta_ik_)
            delta = scale_delta_ik_ * (delta / max_delta);
        for (int j = 0; j < 3; ++j)
            q_all_des(joints[j]) =
                std::max(std::min(q_all_des(joints[j]) - delta[j], q_motors_max_(motors[j])),
                         q_motors_min_(motors[j]));
    }
    return false;
}

// Rates for a saturated pose. Held knees get zero rate; the other IK joints solve the kept
// task rows in the least-squares sense, with the COM-height row dropped when the stance knee
// is held. A held stance knee alone leaves a square system that keeps the exact-rate
// tolerance of walking_compute_ik; a held swing knee leaves more rows than joints.
bool AlipController::walking_saturated_rates(
    Ref<Matrix<double, 30, 1>> qdot_all_des, const Ref<const Matrix<double, 30, 1>> q_all_des,
    const Ref<const Matrix<double, 1, 1>> st_heading_mat, const Ref<const Vector4d> target_rate,
    const Ref<const Matrix<double, 30, 1>> qdot_all, bool hold_stance_knee,
    bool hold_swing_knee) {
    Matrix<double, 4, constants::NUM_Q_ALL> J;
    if (stance_leg_ == -1)
        gen::kin::Jy_vc_walk_flat_LS(J.reshaped(4 * constants::NUM_Q_ALL, 1), q_all_des,
                                     st_heading_mat);
    else
        gen::kin::Jy_vc_walk_flat_RS(J.reshaped(4 * constants::NUM_Q_ALL, 1), q_all_des,
                                     st_heading_mat);
    if (!J.allFinite())
        return false;
    Matrix<double, constants::NUM_Q_ALL, 1> fixed = qdot_all;
    for (int index : {idx_q_sw_hiproll_, idx_q_sw_hippitch_, idx_q_sw_knee_, idx_q_st_knee_,
                      idx_q_st_KneeToShin_, idx_q_sw_KneeToShin_, idx_q_st_ShinToTarsus_,
                      idx_q_sw_ShinToTarsus_})
        fixed(index) = 0;
    fixed(idx_q_st_hippitch_) = qdot_all(idx_q_st_hippitch_) - 0.5 * qdot_all(idx_q_st_knee_);
    Matrix4d columns;
    int joints[4], count = 0;
    columns.col(count) = J.col(idx_q_sw_hiproll_);
    joints[count++] = idx_q_sw_hiproll_;
    columns.col(count) = J.col(idx_q_sw_hippitch_);
    joints[count++] = idx_q_sw_hippitch_;
    if (!hold_swing_knee) {
        columns.col(count) = J.col(idx_q_sw_knee_) - J.col(idx_q_sw_ShinToTarsus_);
        joints[count++] = idx_q_sw_knee_;
    }
    if (!hold_stance_knee) {
        columns.col(count) = J.col(idx_q_st_knee_) - J.col(idx_q_st_ShinToTarsus_) +
                             0.5 * J.col(idx_q_st_hippitch_);
        joints[count++] = idx_q_st_knee_;
    }
    const int rows = hold_stance_knee ? 3 : 4;
    using Bounded = Matrix<double, Dynamic, Dynamic, 0, 4, 4>;
    const Bounded reduced = columns.topLeftCorner(rows, count);
    const Matrix<double, Dynamic, 1, 0, 4, 1> rhs = (target_rate - J * fixed).head(rows);
    const Matrix<double, Dynamic, 1, 0, 4, 1> rates =
        reduced.completeOrthogonalDecomposition().solve(rhs);
    if (!rates.allFinite())
        return false;
    if (!hold_swing_knee && (reduced * rates - rhs).cwiseAbs().maxCoeff() >
                                1e-8 * (1.0 + target_rate.cwiseAbs().maxCoeff()))
        return false;
    qdot_all_des = fixed;
    for (int i = 0; i < count; ++i)
        qdot_all_des(joints[i]) = rates(i);
    qdot_all_des(idx_q_st_ShinToTarsus_) = -qdot_all_des(idx_q_st_knee_);
    qdot_all_des(idx_q_sw_ShinToTarsus_) = -qdot_all_des(idx_q_sw_knee_);
    qdot_all_des(idx_q_st_hippitch_) =
        fixed(idx_q_st_hippitch_) + 0.5 * qdot_all_des(idx_q_st_knee_);
    return qdot_all_des.allFinite();
}

// Degrade a position solve that stopped on a knee bound; q_all_des holds its last iterate.
// 1. A stance knee on its bound is held and the swing-foot rows are solved alone.
// 2. Otherwise a swing knee on its bound moves the swing xy target toward the measured foot
//    position swing_xy [m, stance-heading frame]: six bisections keep the largest checked
//    fraction of the request, each candidate with the full solve or, on a bounded stance
//    knee, with step 1.
// Any other failure, an infeasible measured-xy candidate or unattainable rates return false
// with the original classification, and the caller raises as before.
bool AlipController::walking_saturate_ik(
    Ref<Matrix<double, 30, 1>> q_all_des, Ref<Matrix<double, 30, 1>> qdot_all_des, double kx,
    double ky, const Ref<const Vector4d> target, const Ref<const Vector4d> target_rate,
    const Ref<const Vector2d> swing_xy, const Ref<const Matrix<double, 30, 1>> q_all,
    const Ref<const Matrix<double, 30, 1>> qdot_all) {
    if (!walking_position_failed_ || !swing_xy.allFinite())
        return false;
    const std::string failure = walking_ik_failure_;
    const auto bounded = [&](const Matrix<double, 30, 1> &pose, int coordinate, int motor) {
        return pose(coordinate) == q_motors_min_(motor) || pose(coordinate) == q_motors_max_(motor);
    };
    // The reduced solve restarts from the measured swing joints with the bounded stance knee.
    const auto hold_stance_knee = [&](Matrix<double, 30, 1> &pose, const Vector4d &request) {
        if (!bounded(pose, idx_q_st_knee_, idx_m_st_knee_))
            return false;
        const double knee = pose(idx_q_st_knee_);
        pose = q_all;
        pose(idx_q_st_knee_) = knee;
        pose(idx_q_st_KneeToShin_) = pose(idx_q_sw_KneeToShin_) = 0;
        return walking_solve_swing_rows(pose, st_heading_bos_mat_, request, q_all);
    };
    Matrix<double, 30, 1> pose = q_all_des;
    bool hold_stance = hold_stance_knee(pose, target);
    bool hold_swing = false;
    double fraction = 1;
    if (!hold_stance) {
        if (!bounded(pose, idx_q_sw_knee_, idx_m_sw_knee_)) {
            walking_ik_failure_ = failure + "; reach_saturation=no_bounded_knee";
            return false;
        }
        hold_swing = true;
        const Matrix<double, 30, 1> zero = Matrix<double, 30, 1>::Zero();
        Matrix<double, 30, 1> candidate, rates;
        bool held = false;
        const auto feasible = [&](double part) {
            Vector4d request = target;
            request.head<2>() = swing_xy + part * (target.head<2>() - swing_xy);
            held = false;
            if (walking_compute_ik(candidate, rates, kx, ky, st_heading_bos_mat_, request,
                                   Vector4d::Zero(), q_all, zero))
                return true;
            held = hold_stance_knee(candidate, request);
            return held;
        };
        if (!feasible(0)) {
            walking_ik_failure_ = failure + "; reach_saturation=measured_xy_infeasible";
            return false;
        }
        pose = candidate;
        hold_stance = held;
        double lower = 0, upper = 1;
        for (int i = 0; i < 6; ++i) {
            const double part = 0.5 * (lower + upper);
            if (feasible(part)) {
                lower = part;
                pose = candidate;
                hold_stance = held;
            } else {
                upper = part;
            }
        }
        fraction = lower;
    }
    if (!walking_saturated_rates(qdot_all_des, pose, st_heading_bos_mat_, target_rate, qdot_all,
                                 hold_stance, hold_swing)) {
        walking_ik_failure_ = failure + "; reach_saturation=rates_unattainable";
        return false;
    }
    q_all_des = pose;
    walking_position_failed_ = false;
    walking_ik_failure_.clear();
    walking_saturation_fraction_ = fraction;
    walking_saturation_holds_stance_ = hold_stance;
    ++walking_saturation_steps_;
    return true;
}

void AlipController::walking_compute_desired_motors(
    Ref<Matrix<double, NUM_MOTORS, 1>> q_motors_des,
    Ref<Matrix<double, NUM_MOTORS, 1>> qdot_motors_des,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all_des,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all_des) {
    if (!std::isfinite(external_hip_yaw_weight_) || external_hip_yaw_weight_ < 0.0 ||
        external_hip_yaw_weight_ > 1.0 ||
        (external_hip_yaw_weight_ > 0.0 &&
         (!external_hip_yaw_target_.allFinite() ||
          external_hip_yaw_target_.cwiseAbs().maxCoeff() > 0.04 ||
          !std::isfinite(heading_correction_) || std::abs(heading_correction_) > 0.04))) {
        throw std::invalid_argument("External hip yaw requires weight [0,1] and poses +/-0.04 rad");
    }
    double target_stance_offset;
    transform_utils::Wrap_To_Pi(target_stance_offset, target_heading_ - st_heading_bos_);
    q_motors_des(DigitMotors::LeftHipYaw) = stance_leg_ * heading_correction_;
    q_motors_des(DigitMotors::RightHipYaw) = -stance_leg_ * heading_correction_;
    if (external_hip_yaw_weight_ > 0.0) {
        for (int side = 0; side < 2; ++side) {
            const int motor = side == 0 ? DigitMotors::LeftHipYaw : DigitMotors::RightHipYaw;
            q_motors_des(motor) = (1.0 - external_hip_yaw_weight_) * q_motors_des(motor) +
                                  external_hip_yaw_weight_ * external_hip_yaw_target_(side);
        }
    }
    qdot_motors_des(DigitMotors::LeftHipYaw) = 0;
    qdot_motors_des(DigitMotors::RightHipYaw) = 0;
    if (stance_leg_ == -1) {
        q_motors_des(DigitMotors::LeftKnee) = q_all_des(DIGIT_Q_COORD::qleftKnee);
        q_motors_des(DigitMotors::RightHipRoll) = q_all_des(DIGIT_Q_COORD::qrightHipRoll);
        q_motors_des(DigitMotors::RightHipPitch) = q_all_des(DIGIT_Q_COORD::qrightHipPitch);
        q_motors_des(DigitMotors::RightKnee) = q_all_des(DIGIT_Q_COORD::qrightKnee);
        qdot_motors_des(DigitMotors::LeftKnee) = qdot_all_des(DIGIT_Q_COORD::qleftKnee);
        qdot_motors_des(DigitMotors::RightHipRoll) = qdot_all_des(DIGIT_Q_COORD::qrightHipRoll);
        qdot_motors_des(DigitMotors::RightHipPitch) = qdot_all_des(DIGIT_Q_COORD::qrightHipPitch);
        qdot_motors_des(DigitMotors::RightKnee) = qdot_all_des(DIGIT_Q_COORD::qrightKnee);
    } else {
        q_motors_des(DigitMotors::LeftHipRoll) = q_all_des(DIGIT_Q_COORD::qleftHipRoll);
        q_motors_des(DigitMotors::LeftHipPitch) = q_all_des(DIGIT_Q_COORD::qleftHipPitch);
        q_motors_des(DigitMotors::LeftKnee) = q_all_des(DIGIT_Q_COORD::qleftKnee);
        q_motors_des(DigitMotors::RightKnee) = q_all_des(DIGIT_Q_COORD::qrightKnee);
        qdot_motors_des(DigitMotors::LeftHipRoll) = qdot_all_des(DIGIT_Q_COORD::qleftHipRoll);
        qdot_motors_des(DigitMotors::LeftHipPitch) = qdot_all_des(DIGIT_Q_COORD::qleftHipPitch);
        qdot_motors_des(DigitMotors::LeftKnee) = qdot_all_des(DIGIT_Q_COORD::qleftKnee);
        qdot_motors_des(DigitMotors::RightKnee) = qdot_all_des(DIGIT_Q_COORD::qrightKnee);
    }
    if (stance_leg_ == -1) {
        q_motors_des(DigitMotors::LeftToeA) = 0;
        q_motors_des(DigitMotors::LeftToeB) = 0;
        double swing_toe_pitch = 0;
        double swing_toe_roll = 0;
        double swing_toeA, swing_toeB;
        AlipController::toe_joints_to_motors(swing_toeA, swing_toeB, swing_toe_pitch,
                                             swing_toe_roll, "right");
        q_motors_des(DigitMotors::RightToeA) = swing_toeA - swing_toe_differential_rad_;
        q_motors_des(DigitMotors::RightToeB) = swing_toeB + swing_toe_differential_rad_;
    } else {
        q_motors_des(DigitMotors::RightToeA) = 0;
        q_motors_des(DigitMotors::RightToeB) = 0;
        double swing_toe_pitch = 0;
        double swing_toe_roll = 0;
        double swing_toeA, swing_toeB;
        AlipController::toe_joints_to_motors(swing_toeA, swing_toeB, swing_toe_pitch,
                                             swing_toe_roll, "left");
        q_motors_des(DigitMotors::LeftToeA) = swing_toeA + swing_toe_differential_rad_;
        q_motors_des(DigitMotors::LeftToeB) = swing_toeB - swing_toe_differential_rad_;
    }
    double shoulder_roll_des = -0.15;
    double shoulder_pitch_des = 1.1;
    double shoulder_yaw_des = 0;
    double elbow_des = -0.145;
    q_motors_des(DigitMotors::LeftShoulderRoll) = shoulder_roll_des;
    q_motors_des(DigitMotors::LeftShoulderPitch) = shoulder_pitch_des;
    q_motors_des(DigitMotors::LeftShoulderYaw) = shoulder_yaw_des;
    q_motors_des(DigitMotors::LeftElbow) = elbow_des;
    q_motors_des(DigitMotors::RightShoulderRoll) = -shoulder_roll_des;
    q_motors_des(DigitMotors::RightShoulderPitch) = -shoulder_pitch_des;
    q_motors_des(DigitMotors::RightShoulderYaw) = -shoulder_yaw_des;
    q_motors_des(DigitMotors::RightElbow) = -elbow_des;
    return;
}

void AlipController::walking_update(
    llapi_command_t &cmd, Ref<Matrix<double, NUM_MOTORS, 1>> q_motors_des,
    Ref<Matrix<double, NUM_MOTORS, 1>> qdot_motors_des, int &stance_leg_output,
    const double &time_system, const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> q_motors,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> qdot_motors,
    const Ref<const Matrix<double, NUM_UNACT_JOINTS, 1>> q_joints,
    const llapi_limits_t *const lim) {
    if (flag_walking_first_iter_) {
        AlipController::walking_initialize(time_system, q_all, qdot_all);
        flag_walking_first_iter_ = false;
    }
    AlipController::walking_check_stance_switch(time_system, q_joints);
    if (stance_switch_) {
        AlipController::walking_update_variables_at_impact(time_system, q_all);
        stance_switch_ = false;
    }
    double kx_world, ky_world, s_time, sdot_time;
    Vector3d p_st_toe_aligned, p_sw_toe_aligned, p_com_wrt_st_aligned, v_com_aligned;
    Vector3d L_st_obs_aligned, L_sw_obs_aligned;
    Vector4d y_vc_walk_flat, ydot_vc_walk_flat;
    AlipController::walking_update_variables_each_loop(
        kx_world, ky_world, s_time, sdot_time, p_st_toe_aligned, p_sw_toe_aligned,
        p_com_wrt_st_aligned, v_com_aligned, L_st_obs_aligned, L_sw_obs_aligned, y_vc_walk_flat,
        ydot_vc_walk_flat, time_system, q_all, qdot_all);
    AlipController::walking_kalman_filter_angular_momentum(p_com_wrt_st_aligned, L_st_obs_aligned);
    // walking_filter_targets was disabled in the original caller.
    Vector4d y_virt_fp_des, ydot_virt_fp_des;
    AlipController::walking_compute_1_step_foot_placement(y_virt_fp_des, ydot_virt_fp_des, s_time,
                                                          sdot_time, kx_world, ky_world,
                                                          p_com_wrt_st_aligned);
    Matrix<double, constants::NUM_Q_ALL, 1> q_all_des, qdot_all_des;
    swing_target_m_ = stance_leg_ * y_virt_fp_des(1);
    swing_measured_m_ = stance_leg_ * (p_sw_toe_aligned(1) - p_st_toe_aligned(1));
    bool ifSuccess = AlipController::walking_compute_ik(q_all_des, qdot_all_des, kx_world, ky_world,
                                                        st_heading_bos_mat_, y_virt_fp_des,
                                                        ydot_virt_fp_des, q_all, qdot_all);
    if (!ifSuccess && saturate_walking_ik_)
        ifSuccess = AlipController::walking_saturate_ik(
            q_all_des, qdot_all_des, kx_world, ky_world, y_virt_fp_des, ydot_virt_fp_des,
            y_vc_walk_flat.head<2>(), q_all, qdot_all);
    if (!ifSuccess)
        throw WalkingIKInfeasible(
            "Walking IK failed: rank, limits, or convergence; no command committed");
    AlipController::walking_compute_desired_motors(q_motors_des, qdot_motors_des, q_all_des,
                                                   qdot_all_des);
    if (s_time > landing_offsets_[0] && (landing_offsets_[1] != 0 || landing_offsets_[2] != 0)) {
        const double remaining = 1.0 - landing_offsets_[0];
        const double u = std::min(1.0, (s_time - landing_offsets_[0]) / remaining);
        const double blend = u * u * (3.0 - 2.0 * u);
        const double slope = 6.0 * u * (1.0 - u) * sdot_time / remaining;
        const auto shift = [&](int motor, double offset) {
            const double target = q_motors_des(motor) + stance_leg_ * offset * blend;
            q_motors_des(motor) = std::max(q_motors_min_[motor], std::min(q_motors_max_[motor], target));
            double &rate = qdot_motors_des(motor);
            rate += stance_leg_ * offset * slope;
            if ((target <= q_motors_min_[motor] && rate < 0) ||
                (target >= q_motors_max_[motor] && rate > 0))
                rate = 0;
        };
        const bool left = stance_leg_ == -1;
        shift(left ? DigitMotors::LeftKnee : DigitMotors::RightKnee, landing_offsets_[1]);
        shift(left ? DigitMotors::RightToeA : DigitMotors::LeftToeA, landing_offsets_[2]);
        shift(left ? DigitMotors::RightToeB : DigitMotors::LeftToeB, -landing_offsets_[2]);
    }
    Matrix<double, NUM_MOTORS, 1> q_motors_error = q_motors - q_motors_des;
    Matrix<double, NUM_MOTORS, 1> motor_torque_command;
    motor_torque_command.setZero();
    stance_leg_output = stance_leg_;
    if (stance_leg_ == -1) {
        motor_torque_command(DigitMotors::LeftHipRoll) =
            -kp_hiproll_st_tuned_ * q_all(DIGIT_Q_COORD::qbase_roll);
        motor_torque_command(DigitMotors::LeftHipPitch) =
            -kp_hippitch_st_tuned_ * -q_all(DIGIT_Q_COORD::qbase_pitch);
        q_motors_des(DigitMotors::LeftHipRoll) =
            -q_all(DIGIT_Q_COORD::qbase_roll) + q_motors(DigitMotors::LeftHipRoll);
        q_motors_des(DigitMotors::LeftHipPitch) =
            q_all(DIGIT_Q_COORD::qbase_pitch) + q_motors(DigitMotors::LeftHipPitch);
        qdot_motors_des(DigitMotors::LeftHipRoll) =
            -qdot_all(DIGIT_Q_COORD::qbase_roll) + qdot_motors(DigitMotors::LeftHipRoll);
        qdot_motors_des(DigitMotors::LeftHipPitch) =
            qdot_all(DIGIT_Q_COORD::qbase_pitch) + qdot_motors(DigitMotors::LeftHipPitch);
        motor_torque_command(DigitMotors::LeftHipYaw) =
            -kp_hipyaw_st_tuned_ * q_motors_error(DigitMotors::LeftHipYaw);
        motor_torque_command(DigitMotors::LeftKnee) =
            -kp_knee_st_tuned_ * q_motors_error(DigitMotors::LeftKnee);
        motor_torque_command(DigitMotors::RightHipRoll) =
            -kp_hiproll_sw_tuned_ * q_motors_error(DigitMotors::RightHipRoll);
        motor_torque_command(DigitMotors::RightHipYaw) =
            -kp_hipyaw_sw_tuned_ * q_motors_error(DigitMotors::RightHipYaw);
        motor_torque_command(DigitMotors::RightHipPitch) =
            -kp_hippitch_sw_tuned_ * q_motors_error(DigitMotors::RightHipPitch);
        motor_torque_command(DigitMotors::RightKnee) =
            -kp_knee_sw_tuned_ * q_motors_error(DigitMotors::RightKnee);
    } else {
        motor_torque_command(DigitMotors::RightHipRoll) =
            -kp_hiproll_st_tuned_ * q_all(DIGIT_Q_COORD::qbase_roll);
        motor_torque_command(DigitMotors::RightHipPitch) =
            -kp_hippitch_st_tuned_ * q_all(DIGIT_Q_COORD::qbase_pitch);
        q_motors_des(DigitMotors::RightHipRoll) =
            -q_all(DIGIT_Q_COORD::qbase_roll) + q_motors(DigitMotors::RightHipRoll);
        q_motors_des(DigitMotors::RightHipPitch) =
            -q_all(DIGIT_Q_COORD::qbase_pitch) + q_motors(DigitMotors::RightHipPitch);
        qdot_motors_des(DigitMotors::RightHipRoll) =
            -qdot_all(DIGIT_Q_COORD::qbase_roll) + qdot_motors(DigitMotors::RightHipRoll);
        qdot_motors_des(DigitMotors::RightHipPitch) =
            -qdot_all(DIGIT_Q_COORD::qbase_pitch) + qdot_motors(DigitMotors::RightHipPitch);
        motor_torque_command(DigitMotors::LeftHipRoll) =
            -kp_hiproll_sw_tuned_ * q_motors_error(DigitMotors::LeftHipRoll);
        motor_torque_command(DigitMotors::LeftHipYaw) =
            -kp_hipyaw_sw_tuned_ * q_motors_error(DigitMotors::LeftHipYaw);
        motor_torque_command(DigitMotors::LeftHipPitch) =
            -kp_hippitch_sw_tuned_ * q_motors_error(DigitMotors::LeftHipPitch);
        motor_torque_command(DigitMotors::LeftKnee) =
            -kp_knee_sw_tuned_ * q_motors_error(DigitMotors::LeftKnee);
        motor_torque_command(DigitMotors::RightHipYaw) =
            -kp_hipyaw_st_tuned_ * q_motors_error(DigitMotors::RightHipYaw);
        motor_torque_command(DigitMotors::RightKnee) =
            -kp_knee_st_tuned_ * q_motors_error(DigitMotors::RightKnee);
    }
    motor_torque_command(DigitMotors::LeftShoulderRoll) =
        -kp_shoulderroll_tuned_ * q_motors_error(DigitMotors::LeftShoulderRoll);
    motor_torque_command(DigitMotors::LeftShoulderPitch) =
        -kp_shoulderpitch_tuned_ * q_motors_error(DigitMotors::LeftShoulderPitch);
    motor_torque_command(DigitMotors::LeftShoulderYaw) =
        -kp_shoulderyaw_tuned_ * q_motors_error(DigitMotors::LeftShoulderYaw);
    motor_torque_command(DigitMotors::LeftElbow) =
        -kp_elbow_tuned_ * q_motors_error(DigitMotors::LeftElbow);
    motor_torque_command(DigitMotors::RightShoulderRoll) =
        -kp_shoulderroll_tuned_ * q_motors_error(DigitMotors::RightShoulderRoll);
    motor_torque_command(DigitMotors::RightShoulderPitch) =
        -kp_shoulderpitch_tuned_ * q_motors_error(DigitMotors::RightShoulderPitch);
    motor_torque_command(DigitMotors::RightShoulderYaw) =
        -kp_shoulderyaw_tuned_ * q_motors_error(DigitMotors::RightShoulderYaw);
    motor_torque_command(DigitMotors::RightElbow) =
        -kp_elbow_tuned_ * q_motors_error(DigitMotors::RightElbow);
    motor_torque_command(DigitMotors::LeftToeA) =
        -kp_toe_sw_tuned_ * q_motors_error(DigitMotors::LeftToeA);
    motor_torque_command(DigitMotors::LeftToeB) =
        -kp_toe_sw_tuned_ * q_motors_error(DigitMotors::LeftToeB);
    motor_torque_command(DigitMotors::RightToeA) =
        -kp_toe_sw_tuned_ * q_motors_error(DigitMotors::RightToeA);
    motor_torque_command(DigitMotors::RightToeB) =
        -kp_toe_sw_tuned_ * q_motors_error(DigitMotors::RightToeB);
    if (stance_leg_ == -1) {
        motor_torque_command(DigitMotors::LeftKnee) += u_knee_comp_;
        motor_torque_command(DigitMotors::LeftHipRoll) -= u_hiproll_comp_;
    } else {
        motor_torque_command(DigitMotors::RightKnee) -= u_knee_comp_;
        motor_torque_command(DigitMotors::RightHipRoll) += u_hiproll_comp_;
    }
    // saturate_torque_command was disabled in the original walking caller.
    for (int i = 0; i < constants::NUM_ACTUATOR_JOINTS; ++i) {
        cmd.motors[i].torque = motor_torque_command[i];
        qdot_motors_des[i] = std::max(-lim->velocity_limit[i],
                                      std::min(lim->velocity_limit[i], qdot_motors_des[i]));
        cmd.motors[i].velocity = qdot_motors_des[i];
        cmd.motors[i].damping = 0.8 * lim->damping_limit[i];
    }
    if (stance_leg_ == -1) {
        cmd.motors[DigitMotors::LeftToeA].torque = 0;
        cmd.motors[DigitMotors::LeftToeB].torque = 0;
        cmd.motors[DigitMotors::LeftToeA].damping = 0;
        cmd.motors[DigitMotors::LeftToeB].damping = 0;
    } else {
        cmd.motors[DigitMotors::RightToeA].torque = 0;
        cmd.motors[DigitMotors::RightToeB].torque = 0;
        cmd.motors[DigitMotors::RightToeA].damping = 0;
        cmd.motors[DigitMotors::RightToeB].damping = 0;
    }
    cmd.fallback_opmode = Locomotion;
    cmd.apply_command = true;
    // The walking logging call was disabled in the original caller.
    return;
}
