#include "alip_controller.hpp"
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Eigen;

void AlipController::standing_analytic_log_data(
    const double &time_system, const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> q_motors_act,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> qdot_motors_act,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> q_motors_des,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> qdot_motors_des,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> motor_torque_command,
    const Ref<const Matrix<double, 3, 1>> y_vc_stand,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all_des,
    const Ref<const Vector4d> h_geom_act, const Ref<const Vector4d> h_geom_des,
    const Ref<const Vector3d> p_com, const Ref<const Vector3d> p_left_toe,
    const Ref<const Vector3d> p_right_toe) {
    ctrl_logfile_.open(path_to_log_, std::ofstream::out | std::ofstream::app);
    // Preserve the original actual write order: h_geom_des before h_geom_act.
    ctrl_logfile_ << std::fixed << time_system << ",\n";
    for (auto i : std::vector<double>(q_all.data(), q_all.data() + q_all.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(qdot_all.data(), qdot_all.data() + qdot_all.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(q_motors_act.data(), q_motors_act.data() + q_motors_act.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(qdot_motors_act.data(),
                                      qdot_motors_act.data() + qdot_motors_act.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(q_motors_des.data(), q_motors_des.data() + q_motors_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(qdot_motors_des.data(),
                                      qdot_motors_des.data() + qdot_motors_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(motor_torque_command.data(),
                                      motor_torque_command.data() + motor_torque_command.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(y_vc_stand.data(), y_vc_stand.data() + y_vc_stand.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(q_all_des.data(), q_all_des.data() + q_all_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(h_geom_des.data(), h_geom_des.data() + h_geom_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(h_geom_act.data(), h_geom_act.data() + h_geom_act.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(p_com.data(), p_com.data() + p_com.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(p_left_toe.data(), p_left_toe.data() + p_left_toe.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(p_right_toe.data(), p_right_toe.data() + p_right_toe.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    ctrl_logfile_.close();
    return;
}

void AlipController::standing_numeric_log_data(
    const double &time_system, const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_iter_stand,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_iter_stand,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> q_motors_act,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> qdot_motors_act,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> q_motors_des,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> qdot_motors_des,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> motor_torque_command,
    const Ref<const Matrix<double, 6, 1>> y_vc_stand,
    const Ref<const Matrix<double, 6, 1>> y_vc_stand_des, const Ref<const Matrix<double, 2, 1>> LL,
    const Ref<const Matrix<double, 2, 1>> LL_des,
    const Ref<const Matrix<double, 6, 1>> delta_q_square, const Ref<const Vector3d> p_com,
    const Ref<const Vector3d> p_left_toe, const Ref<const Vector3d> p_right_toe) {
    ctrl_logfile_.open(path_to_log_, std::ofstream::out | std::ofstream::app);
    ctrl_logfile_ << std::fixed << time_system << ",\n";
    for (auto i : std::vector<double>(q_all.data(), q_all.data() + q_all.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(qdot_all.data(), qdot_all.data() + qdot_all.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(q_iter_stand.data(), q_iter_stand.data() + q_iter_stand.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(qdot_iter_stand.data(),
                                      qdot_iter_stand.data() + qdot_iter_stand.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(q_motors_act.data(), q_motors_act.data() + q_motors_act.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(qdot_motors_act.data(),
                                      qdot_motors_act.data() + qdot_motors_act.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(q_motors_des.data(), q_motors_des.data() + q_motors_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(qdot_motors_des.data(),
                                      qdot_motors_des.data() + qdot_motors_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(motor_torque_command.data(),
                                      motor_torque_command.data() + motor_torque_command.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(y_vc_stand.data(), y_vc_stand.data() + y_vc_stand.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(y_vc_stand_des.data(),
                                      y_vc_stand_des.data() + y_vc_stand_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(LL.data(), LL.data() + LL.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(LL_des.data(), LL_des.data() + LL_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(delta_q_square.data(),
                                      delta_q_square.data() + delta_q_square.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(p_com.data(), p_com.data() + p_com.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(p_left_toe.data(), p_left_toe.data() + p_left_toe.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(p_right_toe.data(), p_right_toe.data() + p_right_toe.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    ctrl_logfile_.close();
    return;
}

void AlipController::walking_log_data(
    const double &time_system, const double &s_time, const double &sdot_time,
    const double &kx_world, const double &ky_world, const double &st_heading_bos,
    const int &stance_leg, const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all_des,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all_des,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> q_motors,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> qdot_motors,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> q_motors_des,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> qdot_motors_des,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> motor_torque_command,
    const Ref<const Matrix<double, 4, 1>> y_vc_walk_flat,
    const Ref<const Matrix<double, 4, 1>> ydot_vc_walk_flat,
    const Ref<const Matrix<double, 4, 1>> y_vc_walk_flat_des,
    const Ref<const Matrix<double, 4, 1>> ydot_vc_walk_flat_des,
    const Ref<const Vector3d> p_st_toe_aligned, const Ref<const Vector3d> p_sw_toe_aligned,
    const Ref<const Vector3d> p_com_wrt_st_aligned, const Ref<const Vector3d> v_com_aligned,
    const Ref<const Vector3d> L_st_obs_aligned, const Ref<const Vector3d> L_sw_obs_aligned) {
    // The caller is responsible for opening and closing the stream.
    ctrl_logfile_ << std::fixed << time_system << ",\n";
    ctrl_logfile_ << std::fixed << s_time << ",\n";
    ctrl_logfile_ << std::fixed << sdot_time << ",\n";
    ctrl_logfile_ << std::fixed << kx_world << ",\n";
    ctrl_logfile_ << std::fixed << ky_world << ",\n";
    ctrl_logfile_ << std::fixed << st_heading_bos << ",\n";
    ctrl_logfile_ << std::fixed << stance_leg << ",\n";
    for (auto i : std::vector<double>(q_all.data(), q_all.data() + q_all.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(qdot_all.data(), qdot_all.data() + qdot_all.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(q_all_des.data(), q_all_des.data() + q_all_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(qdot_all_des.data(), qdot_all_des.data() + qdot_all_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(q_motors.data(), q_motors.data() + q_motors.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(qdot_motors.data(), qdot_motors.data() + qdot_motors.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(q_motors_des.data(), q_motors_des.data() + q_motors_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(qdot_motors_des.data(),
                                      qdot_motors_des.data() + qdot_motors_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(motor_torque_command.data(),
                                      motor_torque_command.data() + motor_torque_command.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(y_vc_walk_flat.data(),
                                      y_vc_walk_flat.data() + y_vc_walk_flat.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(ydot_vc_walk_flat.data(),
                                      ydot_vc_walk_flat.data() + ydot_vc_walk_flat.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(y_vc_walk_flat_des.data(),
                                      y_vc_walk_flat_des.data() + y_vc_walk_flat_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(ydot_vc_walk_flat_des.data(),
                             ydot_vc_walk_flat_des.data() + ydot_vc_walk_flat_des.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(p_st_toe_aligned.data(),
                                      p_st_toe_aligned.data() + p_st_toe_aligned.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(p_sw_toe_aligned.data(),
                                      p_sw_toe_aligned.data() + p_sw_toe_aligned.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(p_com_wrt_st_aligned.data(),
                                      p_com_wrt_st_aligned.data() + p_com_wrt_st_aligned.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i :
         std::vector<double>(v_com_aligned.data(), v_com_aligned.data() + v_com_aligned.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(L_st_obs_aligned.data(),
                                      L_st_obs_aligned.data() + L_st_obs_aligned.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    for (auto i : std::vector<double>(L_sw_obs_aligned.data(),
                                      L_sw_obs_aligned.data() + L_sw_obs_aligned.size())) {
        ctrl_logfile_ << i << ",";
    }
    ctrl_logfile_ << ",\n";
    return;
}
