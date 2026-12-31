#ifndef TRAJOPT_HEADERS
#define TRAJOPT_HEADERS

#include "pinocchio/parsers/urdf.hpp"

#include "pinocchio/algorithm/joint-configuration.hpp"
#include "pinocchio/algorithm/jacobian.hpp"
#include "pinocchio/algorithm/kinematics.hpp"
#include "pinocchio/algorithm/kinematics-derivatives.hpp"
#include "pinocchio/algorithm/rnea.hpp"
#include "pinocchio/algorithm/rnea-derivatives.hpp"
#include "pinocchio/algorithm/crba.hpp"

#include <gsl/gsl_vector.h>
#include <gsl/gsl_multiroots.h>

#include <iostream>
// #include "eigen340/Eigen/Dense"
// #include "eigen340/Eigen/Geometry"
#include <Eigen/Dense>
#include <Eigen/Geometry>
#include <vector>
#include <fstream>
#include <string>
#include <memory>
#include <map>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstdio>

#define _USE_MATH_DEFINES

using std::ifstream;
using std::map;
using std::ostream;
using std::string;
using std::stringstream;
using std::vector;

using std::max;
using std::min;

using std::cout;
using std::endl;

#endif
