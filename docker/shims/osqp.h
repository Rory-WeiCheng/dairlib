// solvers/c3.h includes solvers/fast_osqp_solver.h, which needs only the names of
// these types; C3 itself solves its QPs with the OSQP inside Drake's library.
#pragma once

struct OSQPData;
struct OSQPSettings;
struct OSQPWorkspace;
