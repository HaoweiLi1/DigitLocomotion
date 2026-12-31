#include "alip_controller.hpp"
#include <pybind11/embed.h>
#include <Eigen/Geometry>
#include <iostream>
#include <functional>
#include <map>
#include <limits>
#include <stdexcept>
#include <fstream>
using Q = Eigen::Matrix<double, 30, 1>;
using M = Eigen::Matrix<double, 20, 1>;
using P = Eigen::Matrix<double, 10, 1>;
using J4 = Eigen::Matrix<double, 4, 30>;
using Eigen::Vector4d;
static void require(bool b, const std::string &m) {
    if (!b)
        throw std::runtime_error(m);
}
static void close(double a, double b, const std::string &m, double tol = 1e-10) {
    require(std::isfinite(a) && std::isfinite(b) && std::abs(a - b) < tol, m);
}
template <typename F> static void rejects(F f, const std::string &m) {
    bool thrown = false;
    try {
        f();
    } catch (const std::exception &) {
        thrown = true;
    }
    require(thrown, m);
}
static Q pose() {
    Q q;
    q << .003237, -.097065, 1.033634, -.000202, -.010318, -.002164, .36149, .00077, .286025,
        .373352, 0, -.373352, .091354, -.013601, -.1506, 1.0922, .0017, -.1391, -.360407, -.000561,
        -.286076, -.372723, 0, .372723, -.092658, .019828, .1506, -1.0922, -.0017, .1391;
    return q;
}
static llapi_limits_t limits() {
    llapi_limits_t l{};
    const double t[20] = {126.682458, 79.176536,  216.927898, 231.316950, 41.975942,
                          41.975942,  126.682458, 79.176536,  216.927898, 231.316950,
                          41.975942,  41.975942,  126.682458, 126.682458, 79.176536,
                          126.682458, 126.682458, 126.682458, 79.176536,  126.682458};
    for (int i = 0; i < 20; ++i) {
        l.torque_limit[i] = t[i];
        l.damping_limit[i] = 2 + i * .1;
        l.velocity_limit[i] = 5;
    }
    return l;
}
static llapi_observation_t observation(const Q &q, const Q &dq) {
    llapi_observation_t o{};
    auto quat = Eigen::Quaterniond(Eigen::AngleAxisd(q[3], Eigen::Vector3d::UnitZ()) *
                                   Eigen::AngleAxisd(q[4], Eigen::Vector3d::UnitY()) *
                                   Eigen::AngleAxisd(q[5], Eigen::Vector3d::UnitX()));
    o.base.orientation = {quat.w(), quat.x(), quat.y(), quat.z()};
    Eigen::Map<Eigen::Vector3d>(o.base.translation) = q.head<3>();
    Eigen::Map<Eigen::Vector3d>(o.base.linear_velocity) =
        quat.toRotationMatrix().transpose() * dq.head<3>();
    const int mi[20] = {6, 7, 8, 9, -1, -1, 18, 19, 20, 21, -1, -1, 14, 15, 16, 17, 26, 27, 28, 29};
    const int ji[10] = {10, 11, 12, 13, -1, 22, 23, 24, 25, -1};
    for (int i = 0; i < 20; ++i)
        if (mi[i] >= 0) {
            o.motor.position[i] = q[mi[i]];
            o.motor.velocity[i] = dq[mi[i]];
        }
    for (int i = 0; i < 10; ++i)
        if (ji[i] >= 0) {
            o.joint.position[i] = q[ji[i]];
            o.joint.velocity[i] = dq[ji[i]];
        }
    return o;
}
static void evaluate(AlipController &c, const Q &q, Vector4d &y, J4 &J) {
    if (c.stance_leg_ == -1) {
        gen::kin::y_vc_walk_flat_LS(y, q, c.st_heading_bos_mat_);
        gen::kin::Jy_vc_walk_flat_LS(J.reshaped(120, 1), q, c.st_heading_bos_mat_);
    } else {
        gen::kin::y_vc_walk_flat_RS(y, q, c.st_heading_bos_mat_);
        gen::kin::Jy_vc_walk_flat_RS(J.reshaped(120, 1), q, c.st_heading_bos_mat_);
    }
}
static void init(AlipController &c, int side = -1) {
    c.initialize(2, 0);
    c.walking_initialize(0, pose(), Q::Zero());
    if (side == 1)
        c.walking_update_variables_at_impact(.3, pose());
}
static void mapping() {
    AlipController c;
    c.initialize(1, 0);
    auto l = limits();
    llapi_observation_t o{};
    o.base.orientation.w = 1;
    require(constants::NUM_Q_ALL == 30 && NUM_MOTORS == 20 && NUM_UNACT_JOINTS == 10,
            "20/30/10 dimensions");
    for (int i = 0; i < 20; ++i) {
        o.motor.position[i] = 10 + i * .17;
        o.motor.velocity[i] = -3 - i * .19;
    }
    for (int i = 0; i < 10; ++i) {
        o.joint.position[i] = 20 + i * .23;
        o.joint.velocity[i] = -5 - i * .31;
    }
    Q q, dq;
    M qm, dqm;
    P qp, dqp;
    double t;
    c.extract_observation(t, q, dq, qm, dqm, qp, dqp, o, &l);
    const int source[24] = {0, 1, 2, 3, 20, 21, 22, 23, 12, 13, 14, 15,
                            6, 7, 8, 9, 25, 26, 27, 28, 16, 17, 18, 19};
    for (int i = 0; i < 24; ++i) {
        int src = source[i];
        close(q[i + 6], src < 20 ? o.motor.position[src] : o.joint.position[src - 20],
              "position " + std::to_string(i));
        close(dq[i + 6], src < 20 ? o.motor.velocity[src] : o.joint.velocity[src - 20],
              "velocity " + std::to_string(i));
    }
    for (int i = 0; i < 20; ++i) {
        close(qm[i], o.motor.position[i], "motor position");
        close(dqm[i], o.motor.velocity[i], "motor velocity");
    }
    for (int i = 0; i < 10; ++i) {
        close(qp[i], o.joint.position[i], "passive position");
        close(dqp[i], o.joint.velocity[i], "passive velocity");
    }
}
static void frames() {
    AlipController c;
    c.initialize(0, 0);
    Q q = pose(), dq = Q::Zero();
    q[3] = .7;
    q[4] = -.28;
    q[5] = .35;
    dq.head<3>() << 1, -2, .5;
    auto o = observation(q, dq);
    o.base.angular_velocity[0] = .4;
    o.base.angular_velocity[1] = -.6;
    o.base.angular_velocity[2] = .8;
    Q qr, dqr;
    M qm, dqm;
    P qp, dqp;
    double t;
    auto l = limits();
    c.extract_observation(t, qr, dqr, qm, dqm, qp, dqp, o, &l);
    require((dqr.head<3>() - dq.head<3>()).norm() < 1e-12, "full body-to-world linear velocity");
    double r = q[5], p = q[4];
    Eigen::Vector3d expected;
    expected << (std::sin(r) * (-.6) + std::cos(r) * .8) / std::cos(p),
        std::cos(r) * (-.6) - std::sin(r) * .8,
        .4 + std::tan(p) * (std::sin(r) * (-.6) + std::cos(r) * .8);
    require((dqr.segment<3>(3) - expected).norm() < 1e-12,
            "Euler rates from body angular velocity");
    o.base.orientation = {0, 0, 0, 0};
    rejects([&] { c.extract_observation(t, qr, dqr, qm, dqm, qp, dqp, o, &l); },
            "reject zero quaternion");
}
static void indexes_limits() {
    AlipController c;
    init(c);
    const double lo[20] = {-60,   -40,   -60, -71,  -55.4, -52.3, -60, -40,  -90,  -50,
                           -55.4, -52.3, -75, -145, -100,  -77.5, -75, -145, -100, -77.5};
    const double hi[20] = {60,   40,    90, 50,  51.3, 72.45, 60, 40,  60,  71,
                           51.3, 72.45, 75, 145, 100,  77.5,  75, 145, 100, 77.5};
    for (int i = 0; i < 20; ++i) {
        close(c.q_motors_min_[i], lo[i] * M_PI / 180, "motor min " + std::to_string(i));
        close(c.q_motors_max_[i], hi[i] * M_PI / 180, "motor max " + std::to_string(i));
    }
    for (int side : {-1, 1, -1}) {
        if (c.stance_leg_ != side)
            c.walking_update_variables_at_impact(.3, pose());
        int qs = side == -1 ? 6 : 18, qw = side == -1 ? 18 : 6, ms = side == -1 ? 0 : 6,
            mw = side == -1 ? 6 : 0;
        require(c.idx_q_st_hiproll_ == qs && c.idx_q_st_hipyaw_ == qs + 1 &&
                    c.idx_q_st_hippitch_ == qs + 2 && c.idx_q_st_knee_ == qs + 3 &&
                    c.idx_q_st_KneeToShin_ == qs + 4 && c.idx_q_st_ShinToTarsus_ == qs + 5,
                "stance generalized indexes");
        require(c.idx_q_sw_hiproll_ == qw && c.idx_q_sw_hipyaw_ == qw + 1 &&
                    c.idx_q_sw_hippitch_ == qw + 2 && c.idx_q_sw_knee_ == qw + 3 &&
                    c.idx_q_sw_KneeToShin_ == qw + 4 && c.idx_q_sw_ShinToTarsus_ == qw + 5,
                "swing generalized indexes");
        require(c.idx_m_st_hiproll_ == ms && c.idx_m_st_hipyaw_ == ms + 1 &&
                    c.idx_m_st_hippitch_ == ms + 2 && c.idx_m_st_knee_ == ms + 3 &&
                    c.idx_m_sw_hiproll_ == mw && c.idx_m_sw_hipyaw_ == mw + 1 &&
                    c.idx_m_sw_hippitch_ == mw + 2 && c.idx_m_sw_knee_ == mw + 3,
                "motor indexes");
    }
}
static void configuration() {
    AlipController c;
    c.initialize(1, 0);
    close(c.mass_, 46.2104, "mass");
    close(c.zH_, .95, "height");
    close(c.time_step_period_, .3, "period");
    close(c.kp_toe_st_base_, 200, "stance toe gain");
    close(c.kp_hiproll_stand_tuned_, 500, "standing gain");
    close(c.x_offset_tuned_, 0, "target initialized");
    close(c.roll_offset_tuned_, 0, "roll initialized");
    c.flag_standing_first_iter_ = false;
    c.flag_walking_first_iter_ = false;
    c.x_offset_filtered_ = 1;
    c.initialize(2, 1);
    require(c.flag_standing_first_iter_ && c.flag_walking_first_iter_, "reset mode state");
    close(c.x_offset_filtered_, 0, "reset filters");
    rejects([&] { c.initialize(99, 0); }, "reject invalid mode");
    auto l = limits();
    M u = M::Constant(1e6);
    c.saturate_torque_command(u, &l);
    for (int i = 0; i < 20; ++i)
        close(u[i], l.torque_limit[i], "upper torque bound");
    u.setConstant(-1e6);
    c.saturate_torque_command(u, &l);
    for (int i = 0; i < 20; ++i)
        close(u[i], -l.torque_limit[i], "lower torque bound");
}
static void toe() {
    AlipController c;
    const double coefficients[4][6] = {{-.000020104839746, -.953186364443127, .287300022579382,
                                        .126383330897287, -.104545118387107, .069993489815834},
                                       {-.001510578286345, .956673782118180, .289477357556638,
                                        .130724573976602, .109486127052803, -.052344284202339},
                                       {-.002408137779226, -.954674775623872, .291954695875912,
                                        -.127328321732240, .117814537445815, -.072417634014895},
                                       {.000790978956749, .958090904797311, .294126877935193,
                                        -.124774580828592, -.107364114291381, .055477221375772}};
    for (std::string side : {"left", "right", "else"})
        for (double p : {0., -.2, .3})
            for (double r : {0., -.15, .25}) {
                double a, b;
                c.toe_joints_to_motors(a, b, p, r, side);
                int k = side == "left" ? 0 : 2;
                auto polynomial = [&](int j) {
                    const double *v = coefficients[j];
                    return v[0] + v[1] * p + v[2] * r + v[3] * p * r + v[4] * p * p + v[5] * r * r;
                };
                close(a, polynomial(k), "toe A polynomial");
                close(b, polynomial(k + 1), "toe B polynomial");
            }
}
static void analytic() {
    AlipController c;
    for (std::string side : {"left", "right"})
        for (double la : {.3, .619, .8})
            for (double ll : {.7, .8, .95}) {
                double hip, knee, out_la, out_ll;
                c.standing_analytic_ik_from_thigh_knee(hip, knee, la, ll, side);
                double sign = side == "right" ? -1 : 1;
                c.standing_analytic_fk_from_leg_angle_length(out_la, out_ll, sign * hip + M_PI / 4,
                                                             sign * knee - M_PI / 2);
                close(out_la, la, "analytic angle roundtrip");
                close(out_ll, ll, "analytic length roundtrip");
            }
    double a, b;
    for (double ll : {0., -.1, 2., std::numeric_limits<double>::quiet_NaN()})
        rejects([&] { c.standing_analytic_ik_from_thigh_knee(a, b, .6, ll, "left"); },
                "unreachable analytic IK");
}
static void alip() {
    AlipController c;
    init(c);
    c.p_sw_wrt_st_toe_bos_aligned_ << .02, -.3, .01;
    c.Lx_st_kf_aligned_ = 2;
    c.Ly_st_kf_aligned_ = -3;
    for (int side : {-1, 1})
        for (double vx : {-.2, 0., .2})
            for (double vy : {-.1, 0., .1})
                for (double phase : {0., .2, .5, .8, 1.}) {
                    c.stance_leg_ = side;
                    c.vel_x_des_filtered_ = vx;
                    c.vel_y_des_filtered_ = vy;
                    Vector4d y, dy;
                    c.walking_compute_1_step_foot_placement(y, dy, phase, 1 / .3, 0, 0,
                                                            Eigen::Vector3d(.02, -.15, .95));
                    require(y.allFinite() && dy.allFinite(), "finite ALIP outputs");
                    double B = .5 * (1 - std::cos(M_PI * phase));
                    if (B > 1e-10) {
                        double x = (y[0] - .5 * (1 + std::cos(M_PI * phase)) * .02) / B;
                        double sy = (y[1] - .5 * (1 + std::cos(M_PI * phase)) * (-.3)) / B;
                        require(std::abs(x) <= .7 + 1e-10 && std::abs(sy) >= .1 - 1e-10 &&
                                    std::abs(sy) <= .6 + 1e-10 && side * sy > 0,
                                "foot placement bounds and sign");
                        // Freeze this call's landing solution, then differentiate only the
                        // trajectory phase.
                        auto frozen = [&](double s) {
                            Vector4d v;
                            v[0] = .5 * (.02 - x) * std::cos(M_PI * s) + .5 * (.02 + x);
                            v[1] = .5 * (-.3 - sy) * std::cos(M_PI * s) + .5 * (-.3 + sy);
                            const double a = (0 - .01 - (.1 - .01) / .5) / (1 - .5);
                            const double b = -a - .01;
                            v[2] = a * s * s + b * s + .01;
                            v[3] = .95;
                            return v;
                        };
                        Vector4d derivative =
                            (frozen(phase + 1e-6) - frozen(phase - 1e-6)) / (2e-6 * .3);
                        require((derivative - dy).cwiseAbs().maxCoeff() < 1e-7,
                                "frozen-landing trajectory derivative");
                    }
                }
    Vector4d y, dy;
    // World-command mode must equal an independently rotated stance-frame command.
    for (double heading : {-.8, .0, .6}) {
        AlipController world, stance;
        init(world);
        init(stance);
        const Eigen::Matrix3d rotation =
            Eigen::AngleAxisd(heading, Eigen::Vector3d::UnitZ()).toRotationMatrix();
        for (auto *controller : {&world, &stance}) {
            controller->Rz_st_heading_bos_ = rotation;
            controller->stance_leg_ = -1;
            controller->p_sw_wrt_st_toe_bos_aligned_ << .02, -.3, .01;
            controller->Lx_st_kf_aligned_ = 2;
            controller->Ly_st_kf_aligned_ = -3;
        }
        world.world_velocity_commands_ = true;
        world.vel_x_des_filtered_ = .2;
        world.vel_y_des_filtered_ = -.03;
        const Eigen::Vector3d rotated = rotation.transpose() * Eigen::Vector3d(.2, -.03, 0);
        stance.vel_x_des_filtered_ = rotated.x();
        stance.vel_y_des_filtered_ = rotated.y();
        Vector4d expected, expected_rate;
        world.walking_compute_1_step_foot_placement(y, dy, .4, 1 / .3, 0, 0,
                                                    Eigen::Vector3d(.02, -.15, .95));
        stance.walking_compute_1_step_foot_placement(expected, expected_rate, .4, 1 / .3, 0, 0,
                                                     Eigen::Vector3d(.02, -.15, .95));
        require((y - expected).norm() < 1e-13 && (dy - expected_rate).norm() < 1e-13,
                "world velocity conversion matches analytical rotation");
        world.height_rate_m_s_ = -.04;
        world.walking_compute_1_step_foot_placement(y, dy, .4, 1 / .3, 0, 0,
                                                    Eigen::Vector3d(.02, -.15, .95));
        require(dy(3) == -.04 && y(3) == world.zH_, "dynamic COM target and rate");
        world.initialize(2, 0);
        require(world.height_rate_m_s_ == 0, "reset clears vertical COM velocity");
        require(!world.world_velocity_commands_, "reset restores legacy command frame");
    }
    for (int which = 0; which < 5; ++which) {
        AlipController bad;
        init(bad);
        if (which == 0)
            bad.mass_ = 0;
        if (which == 1)
            bad.zH_ = -1;
        if (which == 2)
            bad.time_step_period_ = 0;
        if (which == 3)
            bad.s_clearance_ = 0;
        if (which == 4)
            bad.s_clearance_ = 1;
        rejects(
            [&] {
                bad.walking_compute_1_step_foot_placement(y, dy, .5, 3, 0, 0,
                                                          Eigen::Vector3d::Zero());
            },
            "invalid ALIP configuration");
    }
}

static void ik_near_rank() {
    // Reachable targets from two valid, poorly conditioned robot configurations.
    const double poses[2][30] = {
        {0.047084640099110252,
         -0.099859719494534899,
         1.0457053608335174,
         0.00027813032325053736,
         -0.028445599390475657,
         6.1020146196452278e-05,
         0.09246562267858649,
         -0.0019513586264666427,
         1.1788849367081251,
         -1.0649504738092381,
         0,
         1.0649504738092381,
         0.15634511241006602,
         -0.031270446441348021,
         -0.1505958537761177,
         1.092198785276953,
         0.0017019231119715982,
         -0.13909721750539947,
         0.14322064197995843,
         0.0018572605029592258,
         -0.32583049376985063,
         -0.50653706945409183,
         0,
         0.50653706945409183,
         -0.15743489537625882,
         0.030871841791264971,
         0.15059585401526862,
         -1.0921987852498689,
         -0.0017019230224409624,
         0.139097217495873},
        {0.047084640099110252,
         -0.099859719494534899,
         1.0457053608335174,
         0.00027813032325053736,
         -0.028445599390475657,
         6.1020146196452278e-05,
         -0.27475820842080523,
         -0.0019513586264666427,
         1.5415426199015101,
         -1.0366759208565357,
         0,
         1.0366759208565357,
         0.15634511241006602,
         -0.031270446441348021,
         -0.1505958537761177,
         1.092198785276953,
         0.0017019231119715982,
         -0.13909721750539947,
         0.64202260486284435,
         0.0018572605029592258,
         1.0320447675030127,
         -0.60835402381399173,
         0,
         0.60835402381399173,
         -0.15743489537625882,
         0.030871841791264971,
         0.15059585401526862,
         -1.0921987852498689,
         -0.0017019230224409624,
         0.139097217495873},
    };
    for (int sample = 0; sample < 2; ++sample) {
        const int side = sample == 0 ? -1 : 1;
        Q q = Eigen::Map<const Q>(poses[sample]), dq = Q::Zero(), out, rates;
        AlipController c;
        c.initialize(2, 0);
        c.walking_initialize(0, q, dq);
        if (side == 1)
            c.walking_update_variables_at_impact(.3, q);
        close(c.ik_threshold_, .005, "retain numerical rank threshold");
        const int sw = c.idx_q_sw_hiproll_, st = c.idx_q_st_hiproll_;
        Vector4d initial;
        J4 J;
        evaluate(c, q, initial, J);
        Eigen::Matrix4d reduced;
        reduced.col(0) = J.col(sw);
        reduced.col(1) = J.col(sw + 2);
        reduced.col(2) = J.col(sw + 3) - J.col(sw + 5);
        reduced.col(3) = J.col(st + 3) - J.col(st + 5) + .5 * J.col(st + 2);
        auto qr = reduced.colPivHouseholderQr();
        qr.setThreshold(.005);
        require(qr.rank() == 3, "fixture must exercise the previous Rank 3 failure");
        Q target_q = q;
        target_q[sw] += .008;
        target_q[sw + 2] -= .012;
        target_q[sw + 3] += .012;
        target_q[st + 3] += .008;
        target_q[st + 2] += .004;
        target_q[11] = -target_q[9];
        target_q[23] = -target_q[21];
        Vector4d target;
        evaluate(c, target_q, target, J);
        Q known_rates = Q::Zero();
        known_rates[sw] = .001;
        known_rates[sw + 2] = -.002;
        known_rates[sw + 3] = .003;
        known_rates[st + 3] = .002;
        known_rates[11] = -known_rates[9];
        known_rates[23] = -known_rates[21];
        known_rates[st + 2] = .5 * known_rates[st + 3];
        const Vector4d velocity = J * known_rates;
        for (bool moving : {false, true}) {
            Vector4d desired_rate = moving ? velocity : Vector4d::Zero();
            require(c.walking_compute_ik(out, rates, 0, 0, c.st_heading_bos_mat_, target,
                                         desired_rate, q, dq),
                    "reachable near-rank IK must converge");
            Vector4d actual;
            evaluate(c, out, actual, J);
            require((actual - target).cwiseAbs().maxCoeff() < 1e-4, "near-rank position residual");
            require((J * rates - desired_rate).cwiseAbs().maxCoeff() < 1e-8,
                    "near-rank velocity residual");
            require(rates.cwiseAbs().maxCoeff() < .1, "near-rank solution must have bounded rates");
        }
    }
}

static void ik() {
    ik_near_rank();
    double max_j = 0, max_v = 0, max_p = 0;
    for (int side : {-1, 1}) {
        AlipController c;
        init(c, side);
        Q q = pose(), dq = Q::Constant(.003), out, dout;
        Vector4d y;
        J4 J;
        evaluate(c, q, y, J);
        Vector4d dy;
        dy << .01, -.02, .03, -.01;
        require(c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, y, dy, q, dq),
                "already-at-target IK must compute final velocity");
        evaluate(c, out, y, J);
        max_v = std::max(max_v, (J * dout - dy).cwiseAbs().maxCoeff());
        close(out[c.idx_q_st_ShinToTarsus_], -out[c.idx_q_st_knee_], "stance tarsus constraint");
        close(out[c.idx_q_sw_ShinToTarsus_], -out[c.idx_q_sw_knee_], "swing tarsus constraint");
        close(dout[c.idx_q_st_ShinToTarsus_], -dout[c.idx_q_st_knee_], "stance rate constraint");
        close(dout[c.idx_q_sw_ShinToTarsus_], -dout[c.idx_q_sw_knee_], "swing rate constraint");
        close(out[c.idx_q_st_KneeToShin_], 0, "stance shin");
        close(out[c.idx_q_sw_KneeToShin_], 0, "swing shin");
        close(out[c.idx_q_st_hippitch_],
              q[c.idx_q_st_hippitch_] + .5 * (out[c.idx_q_st_knee_] - q[c.idx_q_st_knee_]),
              "hip relation");
        close(dout[c.idx_q_st_hippitch_],
              dq[c.idx_q_st_hippitch_] + .5 * (dout[c.idx_q_st_knee_] - dq[c.idx_q_st_knee_]),
              "hip rate relation");
        const int idx[4] = {c.idx_q_sw_hiproll_, c.idx_q_sw_hippitch_, c.idx_q_sw_knee_,
                            c.idx_q_st_knee_};
        Eigen::Matrix4d reduced;
        for (int i = 0; i < 4; ++i)
            reduced.col(i) = J.col(idx[i]);
        reduced.col(2) -= J.col(c.idx_q_sw_ShinToTarsus_);
        reduced.col(3) -= J.col(c.idx_q_st_ShinToTarsus_);
        reduced.col(3) += .5 * J.col(c.idx_q_st_hippitch_);
        for (int i = 0; i < 4; ++i) {
            Q plus = out, minus = out;
            double h = 1e-6;
            plus[idx[i]] += h;
            minus[idx[i]] -= h;
            if (i == 2) {
                plus[c.idx_q_sw_ShinToTarsus_] -= h;
                minus[c.idx_q_sw_ShinToTarsus_] += h;
            }
            if (i == 3) {
                plus[c.idx_q_st_ShinToTarsus_] -= h;
                minus[c.idx_q_st_ShinToTarsus_] += h;
                plus[c.idx_q_st_hippitch_] += .5 * h;
                minus[c.idx_q_st_hippitch_] -= .5 * h;
            }
            Vector4d yp, ym;
            J4 unused;
            evaluate(c, plus, yp, unused);
            evaluate(c, minus, ym, unused);
            max_j = std::max(max_j, ((yp - ym) / (2 * h) - reduced.col(i)).cwiseAbs().maxCoeff());
        }
        Q reachable = q;
        reachable[idx[0]] += .015;
        reachable[idx[1]] -= .02;
        reachable[idx[2]] += .02;
        reachable[idx[3]] -= .01;
        reachable[c.idx_q_sw_ShinToTarsus_] = -reachable[c.idx_q_sw_knee_];
        reachable[c.idx_q_st_ShinToTarsus_] = -reachable[c.idx_q_st_knee_];
        reachable[c.idx_q_st_hippitch_] =
            q[c.idx_q_st_hippitch_] + .5 * (reachable[c.idx_q_st_knee_] - q[c.idx_q_st_knee_]);
        Vector4d target;
        evaluate(c, reachable, target, J);
        require(c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, target, dy, q, dq),
                "reachable real-kinematics target");
        evaluate(c, out, y, J);
        max_p = std::max(max_p, (y - target).cwiseAbs().maxCoeff());
        max_v = std::max(max_v, (J * dout - dy).cwiseAbs().maxCoeff());
        c.max_iter_ik_ = 1;
        Vector4d far = target;
        far[0] += 10;
        require(!c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, far, dy, q, dq),
                "iteration exhaustion is false");
        require(c.walking_ik_failure_.find("position_not_converged") != std::string::npos &&
                    c.walking_ik_failure_.find("target=") != std::string::npos,
                "unreachable target reports position failure and requested output");
        c.max_iter_ik_ = 20;
        c.ik_threshold_ = 1;
        require(!c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, target, dy, q, dq),
                "low numerical rank is false");
        c.ik_threshold_ = .005;
        c.q_motors_min_[c.idx_m_sw_knee_] = 10;
        require(!c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, target, dy, q, dq),
                "invalid limits are false");
        init(c, side);
        q[0] = std::numeric_limits<double>::quiet_NaN();
        require(!c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, target, dy, q, dq),
                "NaN rejected");
        q[0] = std::numeric_limits<double>::infinity();
        require(!c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, target, dy, q, dq),
                "Inf rejected");
    }
    require(max_j < 1e-7 && max_v < 1e-8 && max_p < 1e-4, "IK residual bounds");
    std::cout << "METRICS jacobian_error=" << max_j << " velocity_residual=" << max_v
              << " position_residual=" << max_p << "\\n";
}
static void numeric_torque() {
    AlipController c;
    c.initialize(1, 1);
    auto l = limits();
    Q q = pose(), dq = Q::Zero();
    dq[6] = .01;
    dq[9] = -.01;
    auto o = observation(q, dq);
    Q qa, dqa;
    M qm, dqm;
    P qp, dqp;
    double t;
    c.extract_observation(t, qa, dqa, qm, dqm, qp, dqp, o, &l);
    llapi_command_t a{}, b{};
    c.standing_numeric_update(a, 0, qa, dqa, qm, dqm, qp, dqp, &l);
    c.standing_numeric_update(b, .0005, qa, dqa, qm, dqm, qp, dqp, &l);
    for (int i = 0; i < 20; ++i) {
        close(a.motors[i].torque, b.motors[i].torque, "torque-only damping persists");
        close(b.motors[i].damping, 0, "no duplicated damping");
    }
    require(l.damping_limit[0] > 0, "caller limits remain intact");
}
static void scheduler_control() {
    AlipController c;
    init(c);
    c.stance_switch_ = false;
    P joints = P::Zero();
#if DIGITRL_ENABLE_TIME_ONLY_STANCE
    c.walking_check_stance_switch(.2, joints);
    require(!c.stance_switch_, "early switch");
    c.walking_check_stance_switch(.3, joints);
    require(c.stance_switch_ && c.stance_leg_ == -1, "only mark switch");
    c.initialize(2, 0);
    auto l = limits();
    auto o = observation(pose(), Q::Zero());
    for (auto &limit : l.velocity_limit)
        limit = .01;
    bool bounded_rate = false;
    for (double time : {0., .3, .6}) {
        py::array_t<double> q(20), dq(20), st(1), v(2);
        v.mutable_at(0) = 0;
        v.mutable_at(1) = 0;
        o.time = time;
        llapi_command_t cmd{};
        c.update(cmd, q, dq, st, v, o, &l);
        int side = st.at(0);
        int toe = side == -1 ? 4 : 10;
        close(cmd.motors[toe].torque, 0, "stance toe A torque");
        close(cmd.motors[toe + 1].torque, 0, "stance toe B torque");
        close(cmd.motors[toe].damping, 0, "stance toe A damping");
        close(cmd.motors[toe + 1].damping, 0, "stance toe B damping");
        for (int i = 0; i < 20; ++i) {
            close(cmd.motors[i].velocity, dq.at(i), "command reference velocity semantics");
            require(std::abs(dq.at(i)) <= l.velocity_limit[i], "walking command speed bound");
            bounded_rate |= std::abs(dq.at(i)) == l.velocity_limit[i];
        }
    }
    require(bounded_rate, "walking fixture exercises speed saturation");
    c.max_iter_ik_ = 1;
    c.zH_ = 5;
    o.time = .6005;
    py::array_t<double> q(20), dq(20), st(1), v(2);
    for (int i = 0; i < 20; ++i) {
        q.mutable_at(i) = 37;
        dq.mutable_at(i) = 41;
    }
    st.mutable_at(0) = 43;
    v.mutable_at(0) = 0;
    v.mutable_at(1) = 0;
    llapi_command_t cmd{};
    cmd.motors[0].torque = 123;
    rejects([&] { c.update(cmd, q, dq, st, v, o, &l); }, "failed walking IK throws");
    close(q.at(0), 37, "q output transactional");
    close(dq.at(0), 41, "dq output transactional");
    close(st.at(0), 43, "stance output transactional");
    close(cmd.motors[0].torque, 123, "command transactional");
#else
    rejects([&] { c.walking_check_stance_switch(.3, joints); },
            "time-only policy OFF rejects walking");
#endif
}
static void arm() {
    AlipController c;
    c.initialize(1, 0);
    Q q = pose(), dq = Q::Zero();
    Eigen::Matrix<double, 1, 1> h;
    h << .2;
    Eigen::Vector3d left, right;
    gen::kin::p_left_hand_wrt_base(left, q, h);
    gen::kin::p_right_hand_wrt_base(right, q, h);
    Eigen::VectorXd y(6), dy = Eigen::VectorXd::Constant(6, .002);
    y << left, right;
    c.standing_compute_arm_ik(q, dq, h, y, dy);
    Eigen::Matrix<double, 3, 30> JL, JR;
    gen::kin::Jp_left_hand_wrt_base(JL.reshaped(90, 1), q, h);
    gen::kin::Jp_right_hand_wrt_base(JR.reshaped(90, 1), q, h);
    Eigen::Matrix<double, 6, 30> J;
    J << JL, JR;
    require((J * dq - dy).norm() < 1e-8, "zero-iteration arm IK velocity");
    c.max_iter_ik_ = 1;
    y.setConstant(100);
    rejects([&] { c.standing_compute_arm_ik(q, dq, h, y, dy); }, "arm nonconvergence diagnostic");
}
static void logging_and_missing_history() {
    AlipController c;
    c.initialize(2, 0);
    rejects([&] { c.walking_constructor(); }, "unknown walking constructor must be explicit");
    rejects([&] { c.torque_compensation(); }, "unknown compensation must be explicit");
    c.compute_grf();
    c.compute_grf();
    c.ramp_torque(1.);
    c.ctrl_logfile_.open("actual_logging.csv");
    Q q = pose(), dq = Q::Zero();
    M m = M::Zero();
    Vector4d y = Vector4d::Zero();
    Eigen::Vector3d v = Eigen::Vector3d::Zero();
    c.walking_log_data(1., .2, 3., 0., 0., .1, -1, q, dq, q, dq, m, m, m, m, m, y, y, y, y, v, v, v,
                       v, v, v);
    c.ctrl_logfile_.close();
    std::ifstream input("actual_logging.csv");
    std::string line;
    int rows = 0;
    while (std::getline(input, line)) {
        if (rows >= 7)
            require(line.size() >= 2 && line.substr(line.size() - 2) == ",,",
                    "preserve trailing two empty CSV fields");
        else
            require(!line.empty() && line.back() == ',', "scalar log row layout");
        ++rows;
    }
    require(rows == 26, "preserve walking log row count");
}
static void swing_toe_targets() {
    AlipController controller;
    controller.initialize(2, 0);
    for (int stance : {-1, 1}) {
        controller.stance_leg_ = stance;
        M neutral = M::Zero(), target = M::Zero(), rates = M::Zero();
        controller.swing_toe_differential_rad_ = 0;
        controller.walking_compute_desired_motors(neutral, rates, pose(), Q::Zero());
        controller.swing_toe_differential_rad_ = .15;
        controller.walking_compute_desired_motors(target, rates, pose(), Q::Zero());
        const int swing_a = stance == -1 ? DigitMotors::RightToeA : DigitMotors::LeftToeA;
        neutral(swing_a) += stance * .15;
        neutral(swing_a + 1) -= stance * .15;
        require(target.isApprox(neutral, 1e-12), "only swing toe pair gets mirrored offset");
        close(rates(swing_a), 0, "static swing toe A reference speed");
        close(rates(swing_a + 1), 0, "static swing toe B reference speed");
    }
}

static void native_yaw_targets() {
    AlipController c;
    c.initialize(2, 0);
    c.stance_leg_ = -1;
    c.heading_correction_ = .03;
    c.target_heading_ = c.st_heading_bos_ = 0;
    M position = M::Zero(), velocity = M::Zero();
    const Q q = pose(), dq = Q::Zero();
    c.walking_compute_desired_motors(position, velocity, q, dq);
    close(position(DigitMotors::LeftHipYaw), -.03, "legacy left hip yaw");
    close(position(DigitMotors::RightHipYaw), .03, "legacy right hip yaw");
    c.external_hip_yaw_weight_ = 1;
    c.external_hip_yaw_target_ << -.02, -.01;
    for (int stance : {-1, 1}) {
        c.stance_leg_ = stance;
        c.walking_compute_desired_motors(position, velocity, q, dq);
        close(position(DigitMotors::LeftHipYaw), -.02, "external left hip yaw");
        close(position(DigitMotors::RightHipYaw), -.01, "external right hip yaw");
    }
    c.external_hip_yaw_weight_ = .5;
    c.walking_compute_desired_motors(position, velocity, q, dq);
    close(position(DigitMotors::LeftHipYaw), .005, "native yaw blend uses current stance");
    close(position(DigitMotors::RightHipYaw), -.02, "native right yaw blend");
    const M before = position;
    c.external_hip_yaw_target_(0) = .05;
    rejects([&] { c.walking_compute_desired_motors(position, velocity, q, dq); },
            "external hip envelope");
    require(position == before, "invalid external yaw does not commit motor targets");
}

// Opt-in saturation of an uncoordinated walking solve that stops on a knee bound.
static void reach_saturation() {
    for (int side : {-1, 1}) {
        AlipController c;
        init(c, side);
        const Q q = pose(), dq = Q::Constant(.003);
        Vector4d measured, y;
        J4 J;
        evaluate(c, q, measured, J);
        const Vector4d rate(.02, -.01, .01, 0);
        const auto on_bound = [&](const Q &out, int coordinate, int motor) {
            return out[coordinate] == c.q_motors_min_[motor] ||
                   out[coordinate] == c.q_motors_max_[motor];
        };
        // The fully extended support leg carries the COM about 1.06 m above its toe here;
        // the raised swing foot stays inside the reach of its own leg at that height.
        Vector4d target = measured;
        target[2] += .05;
        target[3] = 1.3;
        Q out, dout;
        require(!c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, target, rate, q, dq),
                "unreachable COM height fails the complete solve");
        require(c.walking_saturate_ik(out, dout, 0, 0, target, rate, measured.head<2>(), q, dq),
                "bounded stance knee is held");
        require(out.allFinite() && dout.allFinite(), "saturated command is finite");
        require(on_bound(out, c.idx_q_st_knee_, c.idx_m_st_knee_), "stance knee stays on its bound");
        evaluate(c, out, y, J);
        require((y - target).head<3>().cwiseAbs().maxCoeff() < c.tol_ik_,
                "swing-foot rows are satisfied");
        require(y[3] > measured[3] && y[3] < target[3], "COM height is the reachable maximum");
        close(dout[c.idx_q_st_knee_], 0, "held stance knee rate");
        require((J * dout - rate).head<3>().cwiseAbs().maxCoeff() < 1e-8,
                "swing-foot rates are satisfied");
        close(out[c.idx_q_st_hippitch_],
              q[c.idx_q_st_hippitch_] + .5 * (out[c.idx_q_st_knee_] - q[c.idx_q_st_knee_]),
              "support hip relation");
        require(c.walking_saturation_steps_ == 1 && c.walking_saturation_fraction_ == 1 &&
                    c.walking_saturation_holds_stance_ && c.walking_ik_failure_.empty(),
                "height saturation is counted without a failure");

        // A swing target beyond the extended swing leg is moved back toward the measured foot.
        target = measured;
        target[0] += .9;
        require(!c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, target, rate, q, dq),
                "unreachable swing target fails the complete solve");
        require(c.walking_saturate_ik(out, dout, 0, 0, target, rate, measured.head<2>(), q, dq),
                "bounded swing knee bisects the swing target");
        const double fraction = c.walking_saturation_fraction_;
        require(fraction > 0 && fraction < 1 && c.walking_saturation_steps_ == 2,
                "a checked fraction of the request is retained");
        Vector4d applied = target;
        applied.head<2>() = measured.head<2>() + fraction * (target - measured).head<2>();
        evaluate(c, out, y, J);
        const int rows = c.walking_saturation_holds_stance_ ? 3 : 4;
        require((y - applied).head(rows).cwiseAbs().maxCoeff() < c.tol_ik_,
                "retained swing target is satisfied");
        close(dout[c.idx_q_sw_knee_], 0, "held swing knee rate");
        require(out.allFinite() && dout.allFinite(), "bisected command is finite");

        // Failures that no knee bound explains keep their classification.
        target = measured;
        target[3] = std::numeric_limits<double>::quiet_NaN();
        require(!c.walking_compute_ik(out, dout, 0, 0, c.st_heading_bos_mat_, target, rate, q, dq) &&
                    !c.walking_saturate_ik(out, dout, 0, 0, target, rate, measured.head<2>(), q,
                                           dq) &&
                    c.walking_saturation_steps_ == 2,
                "unclassified failures are not saturated");
        c.initialize(2, 0);
        require(c.walking_saturation_steps_ == 0, "initialize resets the saturation count");
    }
}

int main(int argc, char **argv) {
    try {
        py::scoped_interpreter python{};
        std::map<std::string, std::function<void()>> cases = {
            {"mapping", mapping},
            {"frames", frames},
            {"indexes_limits", indexes_limits},
            {"configuration", configuration},
            {"toe", toe},
            {"analytic", analytic},
            {"alip", alip},
            {"ik", ik},
            {"numeric_torque", numeric_torque},
            {"scheduler_control", scheduler_control},
            {"arm", arm},
            {"swing_toe_targets", swing_toe_targets},
            {"native_yaw_targets", native_yaw_targets},
            {"reach_saturation", reach_saturation},
            {"logging_and_missing_history", logging_and_missing_history}};
        if (argc == 2) {
            cases.at(argv[1])();
            std::cout << "PASS " << argv[1] << "\n";
        } else
            for (auto &entry : cases) {
                entry.second();
                std::cout << "PASS " << entry.first << "\n";
            }
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL " << (argc == 2 ? argv[1] : "all") << ": " << e.what() << "\n";
        return 1;
    }
}
