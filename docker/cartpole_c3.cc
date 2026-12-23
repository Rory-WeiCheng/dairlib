// Line-based server around the authors' C3 controller for their cart-pole with
// soft walls (init_cartpole in solvers/test/c3_test.cc).
//
// Usage: cartpole_c3 [wall stiffness in N/m]
//
//   params                -> n m k, then A B D d E F H c of the true LCS, by rows
//   step x[4] error[2]    -> input u and next true state; the controller's model
//                            has c = c_true + error
//   project seed m        -> a random projection problem and the C3MIQP solution
#include <cstdio>
#include <iostream>
#include <random>
#include <sstream>
#include <string>

// The initialisation functions live in the authors' test program.
#define main c3_test_main
#include "solvers/test/c3_test.cc"
#undef main

using dairlib::solvers::C3MIQP;
using dairlib::solvers::LCS;

namespace {

void Print(const MatrixXd& m) {
  for (int i = 0; i < m.rows(); i++) {
    for (int j = 0; j < m.cols(); j++) std::printf("%.17g ", m(i, j));
  }
}

MatrixXd Random(std::mt19937* gen, int rows, int cols) {
  std::normal_distribution<double> normal;
  MatrixXd m(rows, cols);
  for (int i = 0; i < rows; i++) {
    for (int j = 0; j < cols; j++) m(i, j) = normal(*gen);
  }
  return m;
}

}  // namespace

int main(int argc, char* argv[]) {
  int n, m, k, N;
  vector<MatrixXd> A, B, D, E, F, H, Q, R, G, U;
  vector<VectorXd> d, c, xdesired;
  VectorXd x0;
  C3Options options;
  init_cartpole(&n, &m, &k, &N, &A, &B, &D, &d, &E, &F, &H, &c, &Q, &R, &G, &U,
                &x0, &xdesired, &options);
  if (argc > 1) {  // wall stiffness instead of the 100 N/m of init_cartpole
    F = vector<MatrixXd>(N, MatrixXd::Identity(m, m) / std::stod(argv[1]));
  }
  LCS truth(A, B, D, d, E, F, H, c);
  std::cout.rdbuf(nullptr);  // C3::Solve prints Franka-specific debug lines

  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream in(line);
    std::string command;
    in >> command;
    if (command == "params") {
      std::printf("%d %d %d ", n, m, k);
      for (const auto& matrix : {A[0], B[0], D[0]}) Print(matrix);
      Print(d[0]);
      for (const auto& matrix : {E[0], F[0], H[0]}) Print(matrix);
      Print(c[0]);
      Print(x0);
    } else if (command == "step") {
      VectorXd x(n), error(m);
      for (int i = 0; i < n; i++) in >> x(i);
      for (int i = 0; i < m; i++) in >> error(i);
      LCS model(A, B, D, d, E, F, H, vector<VectorXd>(N, c[0] + error));
      C3MIQP controller(model, Q, R, G, U, xdesired, options);
      vector<VectorXd> delta(N, VectorXd::Zero(n + m + k));
      vector<VectorXd> w(N, VectorXd::Zero(n + m + k));
      VectorXd u = controller.Solve(x, delta, w);
      Print(u);
      Print(truth.Simulate(x, u));
    } else if (command == "project") {
      int seed, size;
      in >> seed >> size;
      std::mt19937 gen(seed);
      const int nx = 6, nu = 2, nz = nx + size + nu;
      const MatrixXd root = Random(&gen, size, size);
      const MatrixXd Et = Random(&gen, size, nx);
      const MatrixXd Ft = root * root.transpose() / size +
                          0.05 * MatrixXd::Identity(size, size);
      const MatrixXd Ht = Random(&gen, size, nu);
      const VectorXd ct = Random(&gen, size, 1);
      const VectorXd target = 2 * Random(&gen, nz, 1);
      LCS lcs(MatrixXd::Identity(nx, nx), MatrixXd::Zero(nx, nu),
              MatrixXd::Zero(nx, size), VectorXd::Zero(nx), Et, Ft, Ht, ct, 1);
      vector<MatrixXd> weight(1, MatrixXd::Identity(nz, nz));
      C3MIQP solver(lcs, vector<MatrixXd>(2, MatrixXd::Identity(nx, nx)),
                    vector<MatrixXd>(1, MatrixXd::Identity(nu, nu)), weight,
                    weight, vector<VectorXd>(2, VectorXd::Zero(nx)), options);
      const VectorXd z =
          solver.SolveSingleProjection(weight[0], target, Et, Ft, Ht, ct);
      std::printf("%d %d %d ", nx, size, nu);
      for (const auto& matrix : {Et, Ft, Ht}) Print(matrix);
      Print(ct);
      Print(target);
      Print(z);
    } else {
      return 0;
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  return 0;
}
