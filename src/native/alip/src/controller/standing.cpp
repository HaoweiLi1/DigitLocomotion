#include "alip_controller.hpp"
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

using namespace Eigen;

void AlipController::toe_joints_to_motors(double &toeA, double &toeB, const double &toe_pitch,
                                          const double &toe_roll, const std::string &which_leg) {
    VectorXd coeff_left_toeA(6, 1);
    coeff_left_toeA << -0.000020104839746, -0.953186364443127, 0.287300022579382, 0.126383330897287,
        -0.104545118387107, 0.069993489815834;
    VectorXd coeff_left_toeB(6, 1);
    coeff_left_toeB << -0.001510578286345, 0.956673782118180, 0.289477357556638, 0.130724573976602,
        0.109486127052803, -0.052344284202339;
    VectorXd coeff_right_toeA(6, 1);
    coeff_right_toeA << -0.002408137779226, -0.954674775623872, 0.291954695875912,
        -0.127328321732240, 0.117814537445815, -0.072417634014895;
    VectorXd coeff_right_toeB(6, 1);
    coeff_right_toeB << 0.000790978956749, 0.958090904797311, 0.294126877935193, -0.124774580828592,
        -0.107364114291381, 0.055477221375772;
    if (which_leg == "left") {
        double xp = toe_pitch;
        double xr = toe_roll;
        VectorXd A_left(6, 1);
        A_left << 1.0, xp, xr, xp * xr, xp * xp, xr * xr;
        toeA = A_left.transpose() * coeff_left_toeA;
        toeB = A_left.transpose() * coeff_left_toeB;
    } else {
        double xp = toe_pitch;
        double xr = toe_roll;
        VectorXd A_right(6, 1);
        A_right << 1, xp, xr, xp * xr, xp * xp, xr * xr;
        toeA = A_right.transpose() * coeff_right_toeA;
        toeB = A_right.transpose() * coeff_right_toeB;
    }
    return;
}

void AlipController::standing_analytic_fk_from_leg_angle_length(double &LA, double &LL,
                                                                const double &q_hippitch,
                                                                const double &q_knee) {
    double t2 = q_knee + 7.0 / 2.0e+2;
    double t3 = cos(t2);
    double t4 = t3 * 5.292e-1;
    double t5 = t4 + 5.300526400000001e-1;
    LA = q_hippitch - acos(1.0 / sqrt(t5) * (t4 + 5.601052800000001e-1) * 9.44822373393802e-1) +
         1.0 / 1.0e+1;
    LL = sqrt(t5);
    return;
}

void AlipController::standing_analytic_ik_from_thigh_knee(double &q_hippitch, double &q_knee,
                                                          const double &LA, const double &LL,
                                                          std::string whichLeg) {
    if (!std::isfinite(LA) || !std::isfinite(LL) || LL <= 0 ||
        std::abs(((LL * LL + 3.005264000000002e-2) * 9.44822373393802e-1) / LL) > 1 ||
        std::abs(LL * LL * 1.889644746787604 - 1.001611186696901) > 1)
        throw std::invalid_argument("Analytic IK leg length is outside the reachable domain");
    double t2 = LL * LL;
    q_hippitch = LA + acos(((t2 + 3.005264000000002e-2) * 9.44822373393802e-1) / LL) - 1.0 / 1.0e+1;
    q_knee = -acos(t2 * 1.889644746787604 - 1.001611186696901) - 7.0 / 2.0e+2;
    q_hippitch = q_hippitch - constants::PI / 4.0;
    q_knee = q_knee + constants::PI / 2.0;
    if (whichLeg == "right") {
        q_hippitch = -q_hippitch;
        q_knee = -q_knee;
    }
    return;
}

void AlipController::standing_clamp_targets(
    double &x_offset_clamped, double &y_offset_clamped, double &z_offset_clamped,
    double &yaw_offset_clamped, double &pitch_offset_clamped, double &roll_offset_clamped,
    const double &x_offset_target, const double &y_offset_target, const double &z_offset_target,
    const double &yaw_offset_target, const double &pitch_offset_target,
    const double &roll_offset_target) {
    x_offset_clamped = std::min(std::max(x_offset_target, x_offset_min_), x_offset_max_);
    y_offset_clamped = std::min(std::max(y_offset_target, y_offset_min_), y_offset_max_);
    z_offset_clamped = std::min(std::max(z_offset_target, z_offset_min_), z_offset_max_);
    yaw_offset_clamped = std::min(std::max(yaw_offset_target, yaw_offset_min_), yaw_offset_max_);
    pitch_offset_clamped =
        std::min(std::max(pitch_offset_target, pitch_offset_min_), pitch_offset_max_);
    roll_offset_clamped =
        std::min(std::max(roll_offset_target, roll_offset_min_), roll_offset_max_);
    return;
}

void AlipController::standing_filter_targets(const double &x_offset_clamped,
                                             const double &y_offset_clamped,
                                             const double &z_offset_clamped,
                                             const double &yaw_offset_clamped,
                                             const double &pitch_offset_clamped,
                                             const double &roll_offset_clamped) {
    double a = standing_target_filter_param_;
    x_offset_filtered_ = (1 - a) * x_offset_filtered_ + a * x_offset_clamped;
    y_offset_filtered_ = (1 - a) * y_offset_filtered_ + a * y_offset_clamped;
    z_offset_filtered_ = (1 - a) * z_offset_filtered_ + a * z_offset_clamped;
    yaw_offset_filtered_ = (1 - a) * yaw_offset_filtered_ + a * yaw_offset_clamped;
    pitch_offset_filtered_ = (1 - a) * pitch_offset_filtered_ + a * pitch_offset_clamped;
    roll_offset_filtered_ = (1 - a) * roll_offset_filtered_ + a * roll_offset_clamped;
}

void AlipController::standing_sway(const double &time_digit,
                                   const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
                                   double &x_offset_des, double &y_offset_des, double &z_offset_des,
                                   double &yaw_offset_des, double &pitch_offset_des,
                                   double &roll_offset_des) {
    x_offset_des = x_offset_tuned_;
    y_offset_des = y_offset_tuned_;
    z_offset_des = 0;
    yaw_offset_des = 0;
    pitch_offset_des = 0;
    roll_offset_des = 0;

    if (enable_sway_yaw_) {
        if (sway_yaw_start_) {
            time_sway_yaw_start_ = time_digit;
            sway_yaw_init_ = q_all(DIGIT_Q_COORD::qbase_yaw) - yaw_init_;
            sway_yaw_final_ = sway_yaw_dir_ * sway_yaw_max_;
            sway_yaw_start_ = false;
        }
        double s_sway_yaw = (time_digit - time_sway_yaw_start_) / time_sway_yaw_period_;
        int bezier_degree = 6;
        const int bezier_degree_plus1 = 7;
        Matrix<double, bezier_degree_plus1, 1> alpha_sway_yaw;
        bezier_utils::Smooth_Bezier_Coefficients(sway_yaw_init_, sway_yaw_final_, bezier_degree,
                                                 alpha_sway_yaw);
        yaw_offset_des = bezier_utils::Bezier(s_sway_yaw, alpha_sway_yaw);
        if (s_sway_yaw >= 1) {
            sway_yaw_dir_ *= -1;
            sway_yaw_start_ = true;
        }
    }

    if (enable_sway_pitch_) {
        if (sway_pitch_start_) {
            time_sway_pitch_start_ = time_digit;
            sway_pitch_init_ = q_all(DIGIT_Q_COORD::qbase_pitch);
            sway_pitch_final_ = sway_pitch_dir_ * sway_pitch_max_;
            sway_pitch_start_ = false;
        }
        double s_sway_pitch = (time_digit - time_sway_pitch_start_) / time_sway_pitch_period_;
        int bezier_degree = 6;
        const int bezier_degree_plus1 = 7;
        Matrix<double, bezier_degree_plus1, 1> alpha_sway_pitch;
        bezier_utils::Smooth_Bezier_Coefficients(sway_pitch_init_, sway_pitch_final_, bezier_degree,
                                                 alpha_sway_pitch);
        pitch_offset_des = bezier_utils::Bezier(s_sway_pitch, alpha_sway_pitch);
        if (s_sway_pitch >= 1) {
            sway_pitch_dir_ *= -1;
            sway_pitch_start_ = true;
        }
    }

    if (enable_sway_roll_) {
        if (sway_roll_start_) {
            time_sway_roll_start_ = time_digit;
            sway_roll_init_ = q_all(DIGIT_Q_COORD::qbase_roll);
            sway_roll_final_ = sway_roll_dir_ * sway_roll_max_;
            sway_roll_start_ = false;
        }
        double s_sway_roll = (time_digit - time_sway_roll_start_) / time_sway_roll_period_;
        int bezier_degree = 6;
        const int bezier_degree_plus1 = 7;
        Matrix<double, bezier_degree_plus1, 1> alpha_sway_roll;
        bezier_utils::Smooth_Bezier_Coefficients(sway_roll_init_, sway_roll_final_, bezier_degree,
                                                 alpha_sway_roll);
        roll_offset_des = bezier_utils::Bezier(s_sway_roll, alpha_sway_roll);
        if (s_sway_roll >= 1) {
            sway_roll_dir_ *= -1;
            sway_roll_start_ = true;
        }
    }
    if (enable_sway_crouch_) {
        if (sway_crouch_start_) {
            time_sway_crouch_start_ = time_digit;
            sway_crouch_init_ = q_all(DIGIT_Q_COORD::qbase_pos_z) - standing_com_height_des_;
            if (sway_crouch_dir_ == 1) {
                sway_crouch_final_ = sway_crouch_max_;
            } else {
                sway_crouch_final_ = sway_crouch_min_;
            }
            sway_crouch_start_ = false;
        }
        double s_sway_crouch = (time_digit - time_sway_crouch_start_) / time_sway_crouch_period_;
        int bezier_degree = 6;
        const int bezier_degree_plus1 = 7;
        Matrix<double, bezier_degree_plus1, 1> alpha_sway_crouch;
        bezier_utils::Smooth_Bezier_Coefficients(sway_crouch_init_, sway_crouch_final_,
                                                 bezier_degree, alpha_sway_crouch);
        z_offset_des = bezier_utils::Bezier(s_sway_crouch, alpha_sway_crouch);
        if (s_sway_crouch >= 1) {
            sway_crouch_dir_ *= -1;
            sway_crouch_start_ = true;
        }
    }
    return;
}

void AlipController::standing_compute_arm_ik(
    Ref<Matrix<double, constants::NUM_Q_ALL, 1>> q_all_arm_des,
    Ref<Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all_arm_des,
    const Ref<const Matrix<double, 1, 1>> st_heading, const Ref<const VectorXd> y_vc_arm_des,
    const Ref<const VectorXd> ydot_vc_arm_des) {
    if (y_vc_arm_des.size() != 6 || ydot_vc_arm_des.size() != 6 || !q_all_arm_des.allFinite() ||
        !y_vc_arm_des.allFinite() || !ydot_vc_arm_des.allFinite() || !st_heading.allFinite())
        throw std::invalid_argument("Invalid arm IK inputs");
    const std::vector<int> indices{qleftShoulderRoll, qleftShoulderPitch, qleftShoulderYaw,
                                   qleftElbow,        qrightShoulderRoll, qrightShoulderPitch,
                                   qrightShoulderYaw, qrightElbow};
    Matrix<double, 8, 1> upper;
    upper << degToRad(75), degToRad(145), degToRad(100), degToRad(77.5), degToRad(75),
        degToRad(145), degToRad(100), degToRad(77.5);
    Matrix<double, 30, 1> q = q_all_arm_des;
    Matrix<double, 6, 30> J;
    Matrix<double, 6, 8> reduced;
    ColPivHouseholderQR<Matrix<double, 6, 8>> qr;
    for (int iter = 0; iter <= max_iter_ik_; ++iter) {
        Vector3d left, right;
        gen::kin::p_left_hand_wrt_base(left, q, st_heading);
        gen::kin::p_right_hand_wrt_base(right, q, st_heading);
        Matrix<double, 6, 1> y;
        y << left, right;
        Matrix<double, 3, 30> JL, JR;
        gen::kin::Jp_left_hand_wrt_base(JL.reshaped(90, 1), q, st_heading);
        gen::kin::Jp_right_hand_wrt_base(JR.reshaped(90, 1), q, st_heading);
        J << JL, JR;
        reduced = J(all, indices);
        qr = reduced.colPivHouseholderQr();
        qr.setThreshold(ik_threshold_);
        if (!J.allFinite() || qr.rank() < 6)
            throw std::runtime_error("Arm IK Jacobian has insufficient numerical rank");
        const Matrix<double, 6, 1> error = y - y_vc_arm_des;
        if (error.cwiseAbs().maxCoeff() < tol_ik_ * 10) {
            qdot_all_arm_des.setZero();
            qdot_all_arm_des(indices) = qr.solve(ydot_vc_arm_des);
            if (!qdot_all_arm_des.allFinite())
                throw std::runtime_error("Non-finite arm IK rates");
            q_all_arm_des = q;
            return;
        }
        if (iter == max_iter_ik_)
            break;
        Matrix<double, 8, 1> delta = qr.solve(error);
        if (!delta.allFinite())
            throw std::runtime_error("Non-finite arm IK update");
        double peak = delta.cwiseAbs().maxCoeff();
        if (peak > 2 * scale_delta_ik_)
            delta *= 2 * scale_delta_ik_ / peak;
        q(indices) -= delta;
        for (int j = 0; j < 8; ++j)
            q(indices[j]) = std::min(std::max(q(indices[j]), -upper[j]), upper[j]);
    }
    throw std::runtime_error("Arm IK did not converge within the configured iteration limit");
}

void AlipController::standing_analytic_update(
    llapi_command_t &cmd, const double &time_system,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> q_motors,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> qdot_motors, const llapi_limits_t *const lim) {
    double q_LeftHipRoll_des = 0.3752458;
    double q_LeftHipYaw_des = 0.0;
    double q_LeftShoulderRoll_des = -0.3;
    double q_LeftShoulderPitch_des = 0.943845;
    double q_LeftShoulderYaw_des = 0.0;
    double q_LeftElbow_des = 0.3633;
    double qdot_LeftHipRoll_des = 0.0;
    double qdot_LeftHipYaw_des = 0.0;
    double qdot_LeftHipPitch_des = 0.0;
    double qdot_LeftKnee_des = 0.0;
    double qdot_LeftShoulderRoll_des = 0.0;
    double qdot_LeftShoulderPitch_des = 0.0;
    double qdot_LeftShoulderYaw_des = 0.0;
    double qdot_LeftElbow_des = 0.0;
    double q_RightHipRoll_des = -q_LeftHipRoll_des;
    double q_RightHipYaw_des = -q_LeftHipYaw_des;
    double q_RightShoulderRoll_des = -q_LeftShoulderRoll_des;
    double q_RightShoulderPitch_des = -q_LeftShoulderPitch_des;
    double q_RightShoulderYaw_des = -q_LeftShoulderYaw_des;
    double q_RightElbow_des = -q_LeftElbow_des;
    double qdot_RightHipRoll_des = -qdot_LeftHipRoll_des;
    double qdot_RightHipYaw_des = -qdot_LeftHipYaw_des;
    double qdot_RightHipPitch_des = -qdot_LeftHipPitch_des;
    double qdot_RightKnee_des = -qdot_LeftKnee_des;
    double qdot_RightShoulderRoll_des = -qdot_LeftShoulderRoll_des;
    double qdot_RightShoulderPitch_des = -qdot_LeftShoulderPitch_des;
    double qdot_RightShoulderYaw_des = -qdot_LeftShoulderYaw_des;
    double qdot_RightElbow_des = -qdot_LeftElbow_des;
    double q_LeftHipPitch_des, q_LeftKnee_des, q_RightHipPitch_des, q_RightKnee_des;
    double q_roll = q_all(DIGIT_Q_COORD::qbase_roll);
    double qdot_roll = qdot_all(DIGIT_Q_COORD::qbase_roll);
    double left_roll_tune =
        -kp_lateral_stand_tuned_ * (q_roll - standing_roll_des_analytic_ + shift_lateral_) -
        kd_lateral_stand_tuned_ * qdot_roll;
    double LL_left_des = std::min(LL_des_analytic_ + left_roll_tune, 0.9);
    double right_roll_tune =
        kp_lateral_stand_tuned_ * (q_roll - standing_roll_des_analytic_ + shift_lateral_) +
        kd_lateral_stand_tuned_ * qdot_roll;
    double LL_right_des = std::min(LL_des_analytic_ + right_roll_tune, 0.9);
    AlipController::standing_analytic_ik_from_thigh_knee(q_LeftHipPitch_des, q_LeftKnee_des,
                                                         LA_des_analytic_, LL_left_des, "left");
    AlipController::standing_analytic_ik_from_thigh_knee(q_RightHipPitch_des, q_RightKnee_des,
                                                         LA_des_analytic_, LL_right_des, "right");
    q_LeftKnee_des += 0.3;
    q_RightKnee_des -= 0.3;
    double q_LeftToeA_des, q_LeftToeB_des, q_RightToeA_des, q_RightToeB_des;
    double qdot_LeftToeA_des, qdot_LeftToeB_des, qdot_RightToeA_des, qdot_RightToeB_des;
    Vector3d p_com_world, pdot_com_world;
    gen::kin::p_COM(p_com_world, q_all);
    gen::kin::v_COM(pdot_com_world, q_all, qdot_all);
    Vector3d p_left_toe_world, p_right_toe_world;
    gen::kin::p_LeftToeFront(p_left_toe_world, q_all);
    gen::kin::p_RightToeFront(p_right_toe_world, q_all);
    Matrix3d Rz_heading;
    transform_utils::Euler_Yaw_Angle_To_Rotation_Matrix(Rz_heading,
                                                        q_all(DIGIT_Q_COORD::qbase_yaw));
    Vector3d p_com_aligned = Rz_heading.transpose() * p_com_world;
    Vector3d pdot_com_aligned = Rz_heading.transpose() * pdot_com_world;
    Vector3d p_left_toe_aligned = Rz_heading.transpose() * p_left_toe_world;
    Vector3d p_right_toe_aligned = Rz_heading.transpose() * p_right_toe_world;
    Vector3d p_AvgToe = 0.5 * (p_left_toe_aligned + p_right_toe_aligned);
    double q_ToePitch_error = (p_com_aligned[0] - p_AvgToe[0]);
    q_ToePitch_error = q_ToePitch_error + 0.115254;
    double qdot_ToePitch_error = pdot_com_aligned[0];
    q_LeftToeA_des = q_ToePitch_error + q_motors[DigitMotors::LeftToeA];
    q_LeftToeB_des = -q_ToePitch_error + q_motors[DigitMotors::LeftToeB];
    q_RightToeA_des = -q_ToePitch_error + q_motors[DigitMotors::RightToeA];
    q_RightToeB_des = q_ToePitch_error + q_motors[DigitMotors::RightToeB];
    qdot_LeftToeA_des = qdot_ToePitch_error + qdot_motors[DigitMotors::LeftToeA];
    qdot_LeftToeB_des = qdot_ToePitch_error + qdot_motors[DigitMotors::LeftToeB];
    qdot_RightToeA_des = qdot_ToePitch_error + qdot_motors[DigitMotors::RightToeA];
    qdot_RightToeB_des = qdot_ToePitch_error + qdot_motors[DigitMotors::RightToeB];
    Matrix<double, NUM_MOTORS, 1> q_motors_des, qdot_motors_des;
    q_motors_des << q_LeftHipRoll_des, q_LeftHipYaw_des, q_LeftHipPitch_des, q_LeftKnee_des,
        q_LeftToeA_des, q_LeftToeB_des, q_RightHipRoll_des, q_RightHipYaw_des, q_RightHipPitch_des,
        q_RightKnee_des, q_RightToeA_des, q_RightToeB_des, q_LeftShoulderRoll_des,
        q_LeftShoulderPitch_des, q_LeftShoulderYaw_des, q_LeftElbow_des, q_RightShoulderRoll_des,
        q_RightShoulderPitch_des, q_RightShoulderYaw_des, q_RightElbow_des;
    qdot_motors_des << qdot_LeftHipRoll_des, qdot_LeftHipYaw_des, qdot_LeftHipPitch_des,
        qdot_LeftKnee_des, qdot_LeftToeA_des, qdot_LeftToeB_des, qdot_RightHipRoll_des,
        qdot_RightHipYaw_des, qdot_RightHipPitch_des, qdot_RightKnee_des, qdot_RightToeA_des,
        qdot_RightToeB_des, qdot_LeftShoulderRoll_des, qdot_LeftShoulderPitch_des,
        qdot_LeftShoulderYaw_des, qdot_LeftElbow_des, qdot_RightShoulderRoll_des,
        qdot_RightShoulderPitch_des, qdot_RightShoulderYaw_des, qdot_RightElbow_des;
    Matrix<double, NUM_MOTORS, 1> kp_stand;
    kp_stand << kp_hiproll_stand_tuned_, kp_hipyaw_stand_tuned_, kp_hippitch_stand_tuned_,
        kp_knee_stand_tuned_, kp_toe_stand_tuned_, kp_toe_stand_tuned_, kp_hiproll_stand_tuned_,
        kp_hipyaw_stand_tuned_, kp_hippitch_stand_tuned_, kp_knee_stand_tuned_, kp_toe_stand_tuned_,
        kp_toe_stand_tuned_, kp_shoulderroll_stand_tuned_, kp_shoulderpitch_stand_tuned_,
        kp_shoulderyaw_stand_tuned_, kp_elbow_stand_tuned_, kp_shoulderroll_stand_tuned_,
        kp_shoulderpitch_stand_tuned_, kp_shoulderyaw_stand_tuned_, kp_elbow_stand_tuned_;
    Matrix<double, NUM_MOTORS, 1> q_motors_error = q_motors - q_motors_des;
    Matrix<double, NUM_MOTORS, 1> motor_torque_command = -kp_stand.cwiseProduct(q_motors_error);
    AlipController::saturate_torque_command(motor_torque_command, lim);
    for (int i = 0; i < constants::NUM_ACTUATOR_JOINTS; ++i) {
        cmd.motors[i].torque = motor_torque_command[i];
        cmd.motors[i].velocity = 0.0;
        cmd.motors[i].damping = 1.0 * lim->damping_limit[i];
    }
    cmd.fallback_opmode = Damping;
    cmd.apply_command = true;
    return;
}

void AlipController::standing_numeric_update(
    llapi_command_t &cmd, const double &time_system,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> q_all,
    const Ref<const Matrix<double, constants::NUM_Q_ALL, 1>> qdot_all,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> q_motors,
    const Ref<const Matrix<double, NUM_MOTORS, 1>> qdot_motors,
    const Ref<const Matrix<double, NUM_UNACT_JOINTS, 1>> q_joints,
    const Ref<const Matrix<double, NUM_UNACT_JOINTS, 1>> qdot_joints,
    const llapi_limits_t *const lim) {
    if (flag_standing_first_iter_) {
        yaw_init_ = q_all(DIGIT_Q_COORD::qbase_yaw);
        flag_standing_first_iter_ = false;
    }
    double heading;
    Matrix3d Rz_heading;
    transform_utils::Wrap_To_Pi(heading, q_all(DIGIT_Q_COORD::qbase_yaw));
    transform_utils::Euler_Yaw_Angle_To_Rotation_Matrix(Rz_heading, heading);
    Vector3d p_left_toe_world, p_right_toe_world;
    gen::kin::p_toe_pitch_joint_left(p_left_toe_world, q_all);
    gen::kin::p_toe_pitch_joint_right(p_right_toe_world, q_all);
    Vector3d p_left_toe_aligned = Rz_heading.transpose() * p_left_toe_world;
    Vector3d p_right_toe_aligned = Rz_heading.transpose() * p_right_toe_world;
    Vector3d p_com_world, v_com_world;
    gen::kin::p_COM(p_com_world, q_all);
    gen::kin::v_COM(v_com_world, q_all, qdot_all);
    Vector3d p_com_aligned = Rz_heading.transpose() * p_com_world;
    Vector3d v_com_aligned = Rz_heading.transpose() * v_com_world;
    Matrix<double, 1, 1> LL_left_mat, LL_right_mat;
    gen::kin::LL_left(LL_left_mat, q_all);
    gen::kin::LL_right(LL_right_mat, q_all);
    Matrix<double, 6, 1> y_vc_stand;
    Matrix<double, 1, 1> heading_mat(heading);
    gen::kin::y_vc_stand(y_vc_stand, q_all, heading_mat);
    double x_offset_des, y_offset_des, z_offset_des;
    double yaw_offset_des, pitch_offset_des, roll_offset_des;
    if (enable_sway_yaw_ || enable_sway_pitch_ || enable_sway_roll_ || enable_sway_crouch_) {
        AlipController::standing_sway(time_system, q_all, x_offset_des, y_offset_des, z_offset_des,
                                      yaw_offset_des, pitch_offset_des, roll_offset_des);
    } else {
        x_offset_des = x_offset_tuned_;
        y_offset_des = y_offset_tuned_;
        z_offset_des = z_offset_tuned_;
        yaw_offset_des = yaw_offset_tuned_;
        pitch_offset_des = pitch_offset_tuned_;
        roll_offset_des = roll_offset_tuned_;
    }
    double x_offset_clamped, y_offset_clamped, z_offset_clamped, yaw_offset_clamped,
        pitch_offset_clamped, roll_offset_clamped;
    AlipController::standing_clamp_targets(
        x_offset_clamped, y_offset_clamped, z_offset_clamped, yaw_offset_clamped,
        pitch_offset_clamped, roll_offset_clamped, x_offset_des, y_offset_des, z_offset_des,
        yaw_offset_des, pitch_offset_des, roll_offset_des);
    AlipController::standing_filter_targets(x_offset_clamped, y_offset_clamped,
                                            z_offset_clamped, yaw_offset_clamped,
                                            pitch_offset_clamped, roll_offset_clamped);
    Matrix<double, 6, 1> y_vc_stand_des(
        x_offset_filtered_, -0.5 * step_width_standing_des_ + y_offset_filtered_,
        standing_com_height_des_ + z_offset_filtered_, x_offset_filtered_,
        0.5 * step_width_standing_des_ + y_offset_filtered_,
        standing_com_height_des_ + z_offset_filtered_);
    Matrix<double, constants::NUM_Q_ALL, 1> q_all_des = q_all;
    q_all_des(DIGIT_Q_COORD::qbase_yaw) = yaw_init_ + yaw_offset_filtered_;
    q_all_des(DIGIT_Q_COORD::qbase_pitch) = pitch_offset_filtered_;
    q_all_des(DIGIT_Q_COORD::qbase_roll) = roll_offset_filtered_;
    q_all_des(DIGIT_Q_COORD::qleftHipYaw) = 0;
    q_all_des(DIGIT_Q_COORD::qrightHipYaw) = 0;
    int iter_ik = 1;
    int indices[6] = {DIGIT_Q_COORD::qleftHipRoll,   DIGIT_Q_COORD::qleftHipPitch,
                      DIGIT_Q_COORD::qleftKnee,      DIGIT_Q_COORD::qrightHipRoll,
                      DIGIT_Q_COORD::qrightHipPitch, DIGIT_Q_COORD::qrightKnee};
    Matrix<double, 6, 1> indices_limit_min(degToRad(-60), degToRad(-60), degToRad(-71),
                                           degToRad(-60), degToRad(-90), degToRad(-50));
    Matrix<double, 6, 1> indices_limit_max(degToRad(60), degToRad(90), degToRad(50), degToRad(60),
                                           degToRad(60), degToRad(71));
    Matrix<double, 6, 1> y_vc_stand_ik, y_vc_stand_error, q_all_delta;
    Matrix<double, 6, constants::NUM_Q_ALL> Jy_vc_stand;
    Matrix<double, 6, 6> Jy_vc_stand_square;
    ColPivHouseholderQR<Matrix<double, 6, 6>> Jy_vc_stand_square_QR;
    bool converged = false;
    while (iter_ik <= max_iter_ik_ + 1) {
        q_all_des(DIGIT_Q_COORD::qleftShinToTarsus) = -q_all_des(DIGIT_Q_COORD::qleftKnee);
        q_all_des(DIGIT_Q_COORD::qrightShinToTarsus) = -q_all_des(DIGIT_Q_COORD::qrightKnee);
        gen::kin::y_vc_stand(y_vc_stand_ik, q_all_des, heading_mat);
        y_vc_stand_error = y_vc_stand_ik - y_vc_stand_des;
        if (!y_vc_stand_error.allFinite())
            throw std::runtime_error("Non-finite standing IK residual");
        if (y_vc_stand_error.cwiseAbs().maxCoeff() < tol_ik_) {
            converged = true;
            break;
        }
        if (iter_ik > max_iter_ik_)
            break;
        gen::kin::Jy_vc_stand(Jy_vc_stand.reshaped(6 * constants::NUM_Q_ALL, 1), q_all_des,
                              heading_mat);
        Jy_vc_stand_square = Jy_vc_stand(all, indices);
        Jy_vc_stand_square(all, {2}) =
            Jy_vc_stand_square(all, {2}) - Jy_vc_stand(all, {DIGIT_Q_COORD::qleftShinToTarsus});
        Jy_vc_stand_square(all, {5}) =
            Jy_vc_stand_square(all, {5}) - Jy_vc_stand(all, {DIGIT_Q_COORD::qrightShinToTarsus});
        Jy_vc_stand_square_QR = Jy_vc_stand_square.colPivHouseholderQr();
        Jy_vc_stand_square_QR.setThreshold(ik_threshold_);
        if (Jy_vc_stand_square_QR.rank() < 6) {
            std::cout << "========================\nILL-CONDITIONED JACOBIAN "
                         "\n========================\n\n";
            std::cout << "Rank: " << Jy_vc_stand_square_QR.rank() << "\n\n";
            throw std::runtime_error("Standing IK Jacobian has insufficient numerical rank");
        }
        q_all_delta = Jy_vc_stand_square_QR.solve(y_vc_stand_error);
        if (!q_all_delta.allFinite())
            throw std::runtime_error("Non-finite standing IK update");
        double max_q_all_delta = q_all_delta.cwiseAbs().maxCoeff();
        if (max_q_all_delta > scale_delta_ik_) {
            q_all_delta = scale_delta_ik_ * (q_all_delta / max_q_all_delta);
        }
        q_all_des(indices) -= q_all_delta;
        q_all_des(DIGIT_Q_COORD::qleftHipRoll) =
            std::max(std::min(q_all_des(DIGIT_Q_COORD::qleftHipRoll), indices_limit_max[0]),
                     indices_limit_min[0]);
        q_all_des(DIGIT_Q_COORD::qleftHipPitch) =
            std::max(std::min(q_all_des(DIGIT_Q_COORD::qleftHipPitch), indices_limit_max[1]),
                     indices_limit_min[1]);
        q_all_des(DIGIT_Q_COORD::qleftKnee) =
            std::max(std::min(q_all_des(DIGIT_Q_COORD::qleftKnee), indices_limit_max[2]),
                     indices_limit_min[2]);
        q_all_des(DIGIT_Q_COORD::qrightHipRoll) =
            std::max(std::min(q_all_des(DIGIT_Q_COORD::qrightHipRoll), indices_limit_max[3]),
                     indices_limit_min[3]);
        q_all_des(DIGIT_Q_COORD::qrightHipPitch) =
            std::max(std::min(q_all_des(DIGIT_Q_COORD::qrightHipPitch), indices_limit_max[4]),
                     indices_limit_min[4]);
        q_all_des(DIGIT_Q_COORD::qrightKnee) =
            std::max(std::min(q_all_des(DIGIT_Q_COORD::qrightKnee), indices_limit_max[5]),
                     indices_limit_min[5]);
        iter_ik++;
    }
    if (!converged)
        throw std::runtime_error(
            "Standing IK did not converge within the configured iteration limit");
    Matrix<double, constants::NUM_Q_ALL, 1> qdot_all_des;
    qdot_all_des.setZero();
    Matrix<double, NUM_MOTORS, 1> q_motors_des = q_motors;
    q_motors_des(DigitMotors::LeftHipRoll) = q_all_des(DIGIT_Q_COORD::qleftHipRoll);
    q_motors_des(DigitMotors::LeftHipPitch) = q_all_des(DIGIT_Q_COORD::qleftHipPitch);
    q_motors_des(DigitMotors::LeftKnee) = q_all_des(DIGIT_Q_COORD::qleftKnee);
    q_motors_des(DigitMotors::RightHipRoll) = q_all_des(DIGIT_Q_COORD::qrightHipRoll);
    q_motors_des(DigitMotors::RightHipPitch) = q_all_des(DIGIT_Q_COORD::qrightHipPitch);
    q_motors_des(DigitMotors::RightKnee) = q_all_des(DIGIT_Q_COORD::qrightKnee);
    q_motors_des(DigitMotors::LeftHipYaw) = yaw_offset_filtered_;
    q_motors_des(DigitMotors::RightHipYaw) = yaw_offset_filtered_;
    q_motors_des(DigitMotors::LeftShoulderRoll) = -0.15;
    q_motors_des(DigitMotors::LeftShoulderPitch) = 1.1;
    q_motors_des(DigitMotors::LeftShoulderYaw) = 0;
    q_motors_des(DigitMotors::LeftElbow) = -0.145;
    q_motors_des(DigitMotors::RightShoulderRoll) = 0.15;
    q_motors_des(DigitMotors::RightShoulderPitch) = -1.1;
    q_motors_des(DigitMotors::RightShoulderYaw) = 0;
    q_motors_des(DigitMotors::RightElbow) = 0.145;
    Vector3d com_midpoint_error = p_com_aligned - 0.50 * (p_left_toe_aligned + p_right_toe_aligned);
    double toe_pitch_error = com_midpoint_error[0];
    q_motors_des(DigitMotors::LeftToeA) = q_motors(DigitMotors::LeftToeA) + toe_pitch_error;
    q_motors_des(DigitMotors::LeftToeB) = q_motors(DigitMotors::LeftToeB) - toe_pitch_error;
    q_motors_des(DigitMotors::RightToeA) = q_motors(DigitMotors::RightToeA) - toe_pitch_error;
    q_motors_des(DigitMotors::RightToeB) = q_motors(DigitMotors::RightToeB) + toe_pitch_error;
    Matrix<double, NUM_MOTORS, 1> qdot_motors_des;
    qdot_motors_des.setZero();
    Matrix<double, NUM_MOTORS, 1> q_motors_error = q_motors - q_motors_des;
    Matrix<double, NUM_MOTORS, 1> motor_torque_command;
    motor_torque_command.setZero();
    motor_torque_command(DigitMotors::LeftHipRoll) =
        -kp_hiproll_stand_tuned_ * q_motors_error(DigitMotors::LeftHipRoll);
    motor_torque_command(DigitMotors::LeftHipYaw) =
        -kp_hipyaw_stand_tuned_ * q_motors_error(DigitMotors::LeftHipYaw);
    motor_torque_command(DigitMotors::LeftHipPitch) =
        -kp_hippitch_stand_tuned_ * q_motors_error(DigitMotors::LeftHipPitch);
    motor_torque_command(DigitMotors::LeftKnee) =
        -kp_knee_stand_tuned_ * q_motors_error(DigitMotors::LeftKnee);
    motor_torque_command(DigitMotors::RightHipRoll) =
        -kp_hiproll_stand_tuned_ * q_motors_error(DigitMotors::RightHipRoll);
    motor_torque_command(DigitMotors::RightHipYaw) =
        -kp_hipyaw_stand_tuned_ * q_motors_error(DigitMotors::RightHipYaw);
    motor_torque_command(DigitMotors::RightHipPitch) =
        -kp_hippitch_stand_tuned_ * q_motors_error(DigitMotors::RightHipPitch);
    motor_torque_command(DigitMotors::RightKnee) =
        -kp_knee_stand_tuned_ * q_motors_error(DigitMotors::RightKnee);
    motor_torque_command(DigitMotors::LeftShoulderRoll) =
        -kp_shoulderroll_stand_tuned_ * q_motors_error(DigitMotors::LeftShoulderRoll);
    motor_torque_command(DigitMotors::LeftShoulderPitch) =
        -kp_shoulderpitch_stand_tuned_ * q_motors_error(DigitMotors::LeftShoulderPitch);
    motor_torque_command(DigitMotors::LeftShoulderYaw) =
        -kp_shoulderyaw_stand_tuned_ * q_motors_error(DigitMotors::LeftShoulderYaw);
    motor_torque_command(DigitMotors::LeftElbow) =
        -kp_elbow_stand_tuned_ * q_motors_error(DigitMotors::LeftElbow);
    motor_torque_command(DigitMotors::RightShoulderRoll) =
        -kp_shoulderroll_stand_tuned_ * q_motors_error(DigitMotors::RightShoulderRoll);
    motor_torque_command(DigitMotors::RightShoulderPitch) =
        -kp_shoulderpitch_stand_tuned_ * q_motors_error(DigitMotors::RightShoulderPitch);
    motor_torque_command(DigitMotors::RightShoulderYaw) =
        -kp_shoulderyaw_stand_tuned_ * q_motors_error(DigitMotors::RightShoulderYaw);
    motor_torque_command(DigitMotors::RightElbow) =
        -kp_elbow_stand_tuned_ * q_motors_error(DigitMotors::RightElbow);
    motor_torque_command(DigitMotors::LeftToeA) =
        -kp_toe_stand_tuned_ * q_motors_error(DigitMotors::LeftToeA);
    motor_torque_command(DigitMotors::LeftToeB) =
        -kp_toe_stand_tuned_ * q_motors_error(DigitMotors::LeftToeB);
    motor_torque_command(DigitMotors::RightToeA) =
        -kp_toe_stand_tuned_ * q_motors_error(DigitMotors::RightToeA);
    motor_torque_command(DigitMotors::RightToeB) =
        -kp_toe_stand_tuned_ * q_motors_error(DigitMotors::RightToeB);
    // Preserve the two negations in the original compensation formula.
    double knee_comp = -kp_knee_comp_stand_tuned_ * -com_midpoint_error[1] -
                       kd_knee_comp_stand_tuned_ * -v_com_aligned[1];
    motor_torque_command(DigitMotors::LeftKnee) += knee_comp;
    motor_torque_command(DigitMotors::RightKnee) += knee_comp;
    if (torque_only_) {
        for (int i = 0; i < constants::NUM_ACTUATOR_JOINTS; ++i) {
            motor_torque_command[i] += -1.0 * lim->damping_limit[i] * (qdot_motors[i] - 0.0); // R07
        }
    }
    AlipController::saturate_torque_command(motor_torque_command, lim);
    for (int i = 0; i < constants::NUM_ACTUATOR_JOINTS; ++i) {
        cmd.motors[i].torque = motor_torque_command[i];
        if (torque_only_) {
            cmd.motors[i].velocity = 0.0;
            cmd.motors[i].damping = 0.0;
        } else {
            cmd.motors[i].velocity = 0.0;
            cmd.motors[i].damping = 1.0 * lim->damping_limit[i];
        }
    }
    cmd.fallback_opmode = Locomotion;
    cmd.apply_command = true;
    Matrix<double, 2, 1> LL, LL_des;
    LL << LL_left_mat, LL_right_mat;
    LL_des << 0, 0;
    // The logging call was disabled in the original caller.
    return;
}
