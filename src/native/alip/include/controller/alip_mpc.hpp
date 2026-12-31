#ifndef DIGIT_ALIP_MPC_HPP
#define DIGIT_ALIP_MPC_HPP

#include <Eigen/Dense>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace digit_mpc {
// Three future stance transitions, in a fixed yaw-aligned frame. State is [x, L/(m*h)]
// (or [y, -Lx/(m*h)]) immediately before landing; u is the next foot minus current foot.
// Reset: x+ = x- - u, v+ = v-. Flow: z_next = A(T) * (z - [u, 0]).
inline Eigen::Vector3d solve_axis(const Eigen::Vector2d &impact, double height, double period,
                                const Eigen::Vector3d &position_targets,
                                const Eigen::Vector3d &velocity_targets,
                                const Eigen::Vector3d &step_targets,
                                const Eigen::Vector3d &lower, const Eigen::Vector3d &upper) {
    if (!impact.allFinite() || !position_targets.allFinite() || !velocity_targets.allFinite() ||
        !step_targets.allFinite() || !lower.allFinite() || !upper.allFinite() ||
        !std::isfinite(height) || height <= 0 || !std::isfinite(period) || period <= 0 ||
        (lower.array() > upper.array()).any())
        throw std::invalid_argument("Invalid ALIP-MPC state, bounds or dynamics");
    const double omega = std::sqrt(9.81 / height);
    const double c = std::cosh(omega * period), s = std::sinh(omega * period);
    Eigen::Matrix2d A;
    A << c, s / omega, omega * s, c;
    Eigen::Vector2d free = impact;
    Eigen::Matrix<double, 2, 3> influence = Eigen::Matrix<double, 2, 3>::Zero();
    Eigen::Matrix3d H = 0.01 * Eigen::Matrix3d::Identity();
    Eigen::Vector3d g = -0.01 * step_targets;
    Eigen::Matrix2d W = Eigen::Vector2d(0.1, 1.0).asDiagonal();
    for (int k = 0; k < 3; ++k) {
        free = A * free;
        influence = (A * influence).eval();
        influence.col(k) -= A.col(0);
        const Eigen::Vector2d error =
            free - Eigen::Vector2d(position_targets(k), velocity_targets(k));
        H += influence.transpose() * W * influence;
        g += influence.transpose() * W * error;
    }
    // All 3^3 free/lower/upper active sets: exact box-QP solution, no external solver.
    double best_cost = std::numeric_limits<double>::infinity();
    Eigen::Vector3d best = lower;
    for (int code = 0; code < 27; ++code) {
        int remaining = code;
        bool fixed[3];
        Eigen::Vector3d u = Eigen::Vector3d::Zero();
        for (int j = 0; j < 3; ++j) {
            const int state = remaining % 3;
            remaining /= 3;
            fixed[j] = state != 0;
            if (fixed[j])
                u(j) = state == 1 ? lower(j) : upper(j);
        }
        Eigen::Matrix3d system = H;
        Eigen::Vector3d rhs = -g - H * u;
        for (int j = 0; j < 3; ++j) {
            if (fixed[j]) {
                system.row(j).setZero();
                system.col(j).setZero();
                system(j, j) = 1;
                rhs(j) = 0;
            }
        }
        u += system.ldlt().solve(rhs);
        if ((u.array() < lower.array() - 1e-9).any() ||
            (u.array() > upper.array() + 1e-9).any())
            continue;
        const double cost = 0.5 * u.dot(H * u) + g.dot(u);
        if (cost < best_cost) {
            best_cost = cost;
            best = u;
        }
    }
    if (!std::isfinite(best_cost))
        throw std::runtime_error("ALIP-MPC produced no finite feasible solution");
    return best.cwiseMax(lower).cwiseMin(upper);
}
} // namespace digit_mpc
#endif
