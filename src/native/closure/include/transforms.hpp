#ifndef TRANSFORM_HPP
#define TRANSFORM_HPP

#include "headers.hpp"

typedef pinocchio::SE3Tpl<double> SE3;

// 6x6 spatial transform matrix
class Transform {
  public:
    Eigen::MatrixXd R; // rotation matrix
    Eigen::VectorXd p; // translation vector

    // this is like the right bottom entry of a 4x4 transformation matrix.
    // usually it should be 1, but for derivatives, it should be 0.
    bool ifDerivative = false;

    Transform() {
        R = Eigen::MatrixXd::Identity(3, 3);
        p = Eigen::MatrixXd::Zero(3, 1);
        ifDerivative = false;
    }

    Transform(const Eigen::MatrixXd &R_in, const Eigen::MatrixXd &p_in, const bool i_in = false)
        : R(R_in), p(p_in), ifDerivative(i_in) {}

    Transform(const int jtype, const double theta, const int order = 0) {
        if (order == 0) { // Transform of rotation matrix
            R = Eigen::MatrixXd::Identity(3, 3);
        } else if (order == 1) { // First order derivative of transform of rotation matrix
            R = Eigen::MatrixXd::Zero(3, 3);
        } else if (order == 2) { // Second order derivative of transform of rotation matrix
            R = Eigen::MatrixXd::Zero(3, 3);
        } else if (order == 3) { // Third order derivative of transform of rotation matrix
            R = Eigen::MatrixXd::Zero(3, 3);
        } else {
            cout << "spatial.cpp: Transform(): Unsupported differentiate order!" << endl;
            throw -1;
        }
        p = Eigen::MatrixXd::Zero(3, 1); // translation vector

        ifDerivative = (order > 0);

        if (order == 0) { // original transformation
            if (jtype == 1) {
                R << 1, 0, 0, 0, cos(theta), -sin(theta), 0, sin(theta), cos(theta);
            } else if (jtype == -1) {
                R << 1, 0, 0, 0, cos(theta), sin(theta), 0, -sin(theta), cos(theta);
            } else if (jtype == 2) {
                R << cos(theta), 0, sin(theta), 0, 1, 0, -sin(theta), 0, cos(theta);
            } else if (jtype == -2) {
                R << cos(theta), 0, -sin(theta), 0, 1, 0, sin(theta), 0, cos(theta);
            } else if (jtype == 3) {
                R << cos(theta), -sin(theta), 0, sin(theta), cos(theta), 0, 0, 0, 1;
            } else if (jtype == -3) {
                R << cos(theta), sin(theta), 0, -sin(theta), cos(theta), 0, 0, 0, 1;
            } else if (jtype == 4) {
                p << theta, 0, 0;
            } else if (jtype == 5) {
                p << 0, theta, 0;
            } else if (jtype == 6) {
                p << 0, 0, theta;
            } else {
                cout << "spatial.cpp: Transform(): Unrecognized jtype!" << endl;
                throw -1;
            }
        } else if (order == 1) { // first order derivative
            if (jtype == 1) {
                R << 0, 0, 0, 0, -sin(theta), -cos(theta), 0, cos(theta), -sin(theta);
            } else if (jtype == -1) {
                R << 0, 0, 0, 0, -sin(theta), cos(theta), 0, -cos(theta), -sin(theta);
            } else if (jtype == 2) {
                R << -sin(theta), 0, cos(theta), 0, 0, 0, -cos(theta), 0, -sin(theta);
            } else if (jtype == -2) {
                R << -sin(theta), 0, -cos(theta), 0, 0, 0, cos(theta), 0, -sin(theta);
            } else if (jtype == 3) {
                R << -sin(theta), -cos(theta), 0, cos(theta), -sin(theta), 0, 0, 0, 0;
            } else if (jtype == -3) {
                R << -sin(theta), cos(theta), 0, -cos(theta), -sin(theta), 0, 0, 0, 0;
            } else if (jtype == 4) {
                p << 1, 0, 0;
            } else if (jtype == 5) {
                p << 0, 1, 0;
            } else if (jtype == 6) {
                p << 0, 0, 1;
            } else {
                cout << "spatial.cpp: Transform(): Unrecognized jtype!" << endl;
                throw -1;
            }
        } else if (order == 2) { // Second order derivative
            if (jtype == 1) {
                R << 0, 0, 0, 0, -cos(theta), sin(theta), 0, -sin(theta), -cos(theta);
            } else if (jtype == -1) {
                R << 0, 0, 0, 0, -cos(theta), -sin(theta), 0, sin(theta), -cos(theta);
            } else if (jtype == 2) {
                R << -cos(theta), 0, -sin(theta), 0, 0, 0, sin(theta), 0, -cos(theta);
            } else if (jtype == -2) {
                R << -cos(theta), 0, sin(theta), 0, 0, 0, -sin(theta), 0, -cos(theta);
            } else if (jtype == 3) {
                R << -cos(theta), sin(theta), 0, -sin(theta), -cos(theta), 0, 0, 0, 0;
            } else if (jtype == -3) {
                R << -cos(theta), -sin(theta), 0, sin(theta), -cos(theta), 0, 0, 0, 0;
            } else if (jtype == 4) {
                p << 0, 0, 0;
            } else if (jtype == 5) {
                p << 0, 0, 0;
            } else if (jtype == 6) {
                p << 0, 0, 0;
            } else {
                cout << "spatial.cpp: Transform(): Unrecognized jtype!" << endl;
                throw -1;
            }
        } else if (order == 3) { // Third order derivative
            if (jtype == 1) {
                R << 0, 0, 0, 0, sin(theta), cos(theta), 0, -cos(theta), sin(theta);
            } else if (jtype == -1) {
                R << 0, 0, 0, 0, sin(theta), -cos(theta), 0, cos(theta), sin(theta);
            } else if (jtype == 2) {
                R << sin(theta), 0, -cos(theta), 0, 0, 0, cos(theta), 0, sin(theta);
            } else if (jtype == -2) {
                R << sin(theta), 0, cos(theta), 0, 0, 0, -cos(theta), 0, sin(theta);
            } else if (jtype == 3) {
                R << sin(theta), cos(theta), 0, -cos(theta), sin(theta), 0, 0, 0, 0;
            } else if (jtype == -3) {
                R << sin(theta), -cos(theta), 0, cos(theta), sin(theta), 0, 0, 0, 0;
            } else if (jtype == 4) {
                p << 0, 0, 0;
            } else if (jtype == 5) {
                p << 0, 0, 0;
            } else if (jtype == 6) {
                p << 0, 0, 0;
            } else {
                cout << "spatial.cpp: Transform(): Unrecognized jtype!" << endl;
                throw -1;
            }
        } else {
            cout << "spatial.cpp: Transform(): Unsupported differentiate order!" << endl;
            throw -1;
        }
    }

    Transform operator=(const Transform &x) {
        R = x.R;
        p = x.p;
        ifDerivative = x.ifDerivative;
        return *this;
    }

    Transform operator*(const Transform &x) const {
        bool i = ifDerivative | x.ifDerivative;
        if (x.ifDerivative)
            return Transform(R * x.R, R * x.p, i);
        return Transform(R * x.R, R * x.p + p, i);
    }

    Transform operator*=(const Transform &x) {
        if (x.ifDerivative) {
            p = R * x.p;
        } else {
            p = R * x.p + p;
        }
        R = R * x.R;
        ifDerivative |= x.ifDerivative;
        return *this;
    }

    Transform operator*(const SE3 &x) const {
        return Transform(R * x.rotation(), R * x.translation() + p, ifDerivative);
    }

    Transform operator*=(const SE3 &x) {
        p = R * x.translation() + p;
        R = R * x.rotation();
        return *this;
    }

    Transform inverse() const {
        assert(!ifDerivative);
        return Transform(R.inverse(), -R.colPivHouseholderQr().solve(p));
    }

    friend std::ostream &operator<<(std::ostream &os, const Transform &sRp) {
        os << sRp.R << std::endl << sRp.p;
        return os;
    }
};

#endif
