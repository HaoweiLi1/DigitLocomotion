#ifndef DIGIT_CONSTRAINTS_HPP
#define DIGIT_CONSTRAINTS_HPP

#include "kinematics.hpp"

using namespace pinocchio;

const int numDependentJoints = 24;
const string dependentJointNames[numDependentJoints] = {"Px",
                                                        "Py",
                                                        "Pz",
                                                        "Rx",
                                                        "Ry",
                                                        "Rz",
                                                        "left_achilles_rod",
                                                        "left_ach2",
                                                        "left_tarsus",
                                                        "left_toe_A_rod",
                                                        "left_A2",
                                                        "left_toe_B_rod",
                                                        "left_B2",
                                                        "left_toe_pitch",
                                                        "left_toe_roll",
                                                        "right_achilles_rod",
                                                        "right_ach2",
                                                        "right_tarsus",
                                                        "right_toe_A_rod",
                                                        "right_A2",
                                                        "right_toe_B_rod",
                                                        "right_B2",
                                                        "right_toe_pitch",
                                                        "right_toe_roll"};

const int numIndependentJoints = 12;
const string independentJointNames[numIndependentJoints] = {
    "left_hip_roll",   "left_hip_yaw", "left_hip_pitch", "left_knee",
    "left_toe_A",      "left_toe_B",   "right_hip_roll", "right_hip_yaw",
    "right_hip_pitch", "right_knee",   "right_toe_A",    "right_toe_B"};

class ConstraintsData {
  public:
    // data bank
    Eigen::VectorXd qcopy;
    Eigen::VectorXd cosq;
    Eigen::VectorXd sinq;

    // dep/indep joint indeces
    int dependentJointIds[numDependentJoints] = {0};
    int independentJointIds[numIndependentJoints] = {0};

    // model copy
    const Model *model = nullptr;

    // jtype copy
    Eigen::VectorXi jtype;

    // for contact constraints (forward kinematics mainly)
    Model::JointIndex contact_joint_id = 0;

    std::vector<Transform> dTdq;
    std::vector<std::vector<Transform>> ddTddq;
    std::vector<std::vector<std::vector<Transform>>> dddTdddq;

    Transform startT;

    Transform stance_foot_T;
    Transform stance_foot_endT;

    Transform stance_foot_T_des;

    ConstraintsData() {};

    ConstraintsData(const Model *model_input, const Eigen::VectorXi &jtype_input);

    ~ConstraintsData() {};

    void set_stance_foot_T(const char stanceLeg, const Eigen::MatrixXd &stance_R,
                           const Eigen::VectorXd &stance_p);

    Eigen::VectorXd get_dependent_vector(const Eigen::VectorXd &v);

    Eigen::VectorXd get_independent_vector(const Eigen::VectorXd &v);

    void fill_dependent_vector(Eigen::VectorXd &r, const Eigen::VectorXd &v,
                               const bool setZero = false);

    void fill_independent_vector(Eigen::VectorXd &r, const Eigen::VectorXd &v,
                                 const bool setZero = false);

    void get_dependent_columns(Eigen::MatrixXd &r, const Eigen::MatrixXd &m);

    void get_independent_columns(Eigen::MatrixXd &r, const Eigen::MatrixXd &m);

    void get_dependent_rows(Eigen::MatrixXd &r, const Eigen::MatrixXd &m);

    void get_independent_rows(Eigen::MatrixXd &r, const Eigen::MatrixXd &m);

    void setupJointPosition(Eigen::VectorXd &q);

    // constraint c(q)
    Eigen::VectorXd get_c();

    // J = jacobian(c, q)
    void get_J(Eigen::MatrixXd &J);

    // Jx_partial_dq = jacobian(J * x, q)
    // where x is a vector that is not dependent on q
    void get_Jx_partial_dq(Eigen::MatrixXd &Jx_partial_dq, const Eigen::VectorXd &x);

    // JTx_partial_dq = jacobian(J^T * x, q)
    // where x is a vector that is not dependent on q
    void get_JTx_partial_dq(Eigen::MatrixXd &JTx_partial_dq, const Eigen::VectorXd &x);

    // Jxy_partial_dq = jacobian(jacobian(J * x, q) * y, q)
    // where x and y are vectors that are not dependent on q
    void get_Jxy_partial_dq(Eigen::MatrixXd &Jxy_partial_dq, const Eigen::VectorXd &x,
                            const Eigen::VectorXd &y);
};

int fillDependent_f(const gsl_vector *x, void *params, gsl_vector *f);

int fillDependent_df(const gsl_vector *x, void *params, gsl_matrix *J);

int fillDependent_fdf(const gsl_vector *x, void *params, gsl_vector *f, gsl_matrix *J);

#endif
