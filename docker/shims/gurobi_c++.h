// Stand-in for the part of the Gurobi C++ API that solvers/c3_miqp.cc uses.
//
// Gurobi needs a licence, so the replication image does not contain it.  This
// header lets the authors' c3_miqp.cc compile unchanged and solves the same
// mixed-integer QP (strictly convex cost, linear constraints, a few binaries)
// exactly by branch and bound.  Each node is a QP solved with a dual active-set
// method (Goldfarb-Idnani) written in constraint space.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Dense>

enum GRB_DoubleAttr { GRB_DoubleAttr_X, GRB_DoubleAttr_Start };
constexpr char GRB_BINARY = 'B';
constexpr char GRB_CONTINUOUS = 'C';
constexpr int GRB_MINIMIZE = 1;

class GRBException : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class GRBEnv {
 public:
  explicit GRBEnv(bool = false) {}
  void set(const std::string&, const std::string&) {}
  void start() {}
};

namespace grb_shim {
struct Var {
  double lb, ub;
  char type;
  double x;
};
using Pool = std::vector<Var>;
}  // namespace grb_shim

class GRBVar {
 public:
  GRBVar() = default;
  GRBVar(std::shared_ptr<grb_shim::Pool> pool, int index)
      : pool_(std::move(pool)), index_(index) {}
  void set(GRB_DoubleAttr, double) {}  // MIP starts are only hints
  double get(GRB_DoubleAttr) const { return pool_->at(index_).x; }
  int index() const { return index_; }

 private:
  std::shared_ptr<grb_shim::Pool> pool_;
  int index_ = -1;
};

class GRBLinExpr {
 public:
  GRBLinExpr(double constant = 0) : constant_(constant) {}  // NOLINT
  GRBLinExpr(const GRBVar& v) { terms_[v.index()] = 1; }    // NOLINT
  void addTerms(const double* coeffs, const GRBVar* vars, int count) {
    for (int i = 0; i < count; i++) terms_[vars[i].index()] += coeffs[i];
  }
  GRBLinExpr& Add(const GRBLinExpr& other, double scale) {
    constant_ += scale * other.constant_;
    for (const auto& t : other.terms_) terms_[t.first] += scale * t.second;
    return *this;
  }
  double constant() const { return constant_; }
  const std::map<int, double>& terms() const { return terms_; }

 private:
  double constant_ = 0;
  std::map<int, double> terms_;
};

inline GRBLinExpr operator+(GRBLinExpr a, const GRBLinExpr& b) {
  return a.Add(b, 1);
}
inline GRBLinExpr operator-(GRBLinExpr a, const GRBLinExpr& b) {
  return a.Add(b, -1);
}
inline GRBLinExpr operator*(double s, const GRBLinExpr& a) {
  return GRBLinExpr(0).Add(a, s);
}

/// expr >= 0
struct GRBTempConstr {
  GRBLinExpr expr;
};
inline GRBTempConstr operator>=(const GRBLinExpr& a, const GRBLinExpr& b) {
  return {a - b};
}
inline GRBTempConstr operator<=(const GRBLinExpr& a, const GRBLinExpr& b) {
  return {b - a};
}

class GRBQuadExpr {
 public:
  GRBQuadExpr(double = 0) {}  // NOLINT
  void addTerm(double c, const GRBVar& a) { lin_[a.index()] += c; }
  void addTerm(double c, const GRBVar& a, const GRBVar& b) {
    if (c != 0) quad_[{a.index(), b.index()}] += c;
  }
  const std::map<int, double>& lin() const { return lin_; }
  const std::map<std::pair<int, int>, double>& quad() const { return quad_; }

 private:
  std::map<int, double> lin_;
  std::map<std::pair<int, int>, double> quad_;
};

class GRBModel {
 public:
  explicit GRBModel(const GRBEnv&)
      : pool_(std::make_shared<grb_shim::Pool>()) {}

  GRBVar addVar(double lb, double ub, double, char type) {
    pool_->push_back({lb, ub, type, 0});
    return GRBVar(pool_, static_cast<int>(pool_->size()) - 1);
  }
  void addConstr(const GRBTempConstr& c) { constraints_.push_back(c.expr); }
  void setObjective(const GRBQuadExpr& obj, int) { objective_ = obj; }

  void optimize() {
    BuildMatrices();
    best_ = std::numeric_limits<double>::infinity();
    std::vector<int> fixed(n_bin_, -1);
    Branch(&fixed);
    if (!std::isfinite(best_)) throw GRBException("MIQP is infeasible");
    for (size_t v = 0; v < pool_->size(); v++) {
      auto& var = pool_->at(v);
      var.x = var.type == GRB_BINARY ? best_b_[column_[v]] : best_x_(column_[v]);
      if (var.x < var.lb - 1e-6 || var.x > var.ub + 1e-6) {
        throw GRBException("a variable bound is active: not supported");
      }
    }
  }

 private:
  using VectorXd = Eigen::VectorXd;
  using MatrixXd = Eigen::MatrixXd;

  void BuildMatrices() {
    n_x_ = n_bin_ = 0;
    column_.clear();
    for (const auto& v : *pool_) {
      column_.push_back(v.type == GRB_BINARY ? n_bin_++ : n_x_++);
    }
    // cost 0.5 x'Hx + f'x
    MatrixXd H = MatrixXd::Zero(n_x_, n_x_);
    f_ = VectorXd::Zero(n_x_);
    for (const auto& t : objective_.lin()) f_(column_[t.first]) += t.second;
    for (const auto& t : objective_.quad()) {
      H(column_[t.first.first], column_[t.first.second]) += t.second;
      H(column_[t.first.second], column_[t.first.first]) += t.second;
    }
    // A zero-cost variable (the cart-pole input) gets a negligible cost, which
    // selects the zero solution among the equally good ones.
    for (int i = 0; i < n_x_; i++) {
      if (H(i, i) < 1e-9) H(i, i) += 1e-6;
    }
    H_ = H;
    const int m = static_cast<int>(constraints_.size());
    A_ = MatrixXd::Zero(m, n_x_);
    G_ = MatrixXd::Zero(m, n_bin_);
    c_ = VectorXd::Zero(m);
    for (int i = 0; i < m; i++) {
      c_(i) = constraints_[i].constant();
      for (const auto& t : constraints_[i].terms()) {
        const bool binary = pool_->at(t.first).type == GRB_BINARY;
        (binary ? G_ : A_)(i, column_[t.first]) = t.second;
      }
    }
    const Eigen::LLT<MatrixXd> llt(H);
    HinvAt_ = llt.solve(A_.transpose());
    P_ = A_ * HinvAt_;
    x_free_ = -llt.solve(f_);
    s_free_ = A_ * x_free_;
    tol_ = VectorXd::Constant(m, 1e-9);
    for (int i = 0; i < m; i++) tol_(i) *= 1 + A_.row(i).norm();
  }

  /// Constraint constants for a node; a free binary takes its loosest value.
  VectorXd NodeConstant(const std::vector<int>& fixed) const {
    VectorXd c = c_;
    for (int b = 0; b < n_bin_; b++) {
      c += fixed[b] < 0 ? VectorXd(G_.col(b).cwiseMax(0))
                        : VectorXd(G_.col(b) * fixed[b]);
    }
    return c;
  }

  /// min 0.5 x'Hx + f'x  s.t.  A x + c >= 0.  Returns false if infeasible.
  bool SolveQp(const VectorXd& c, VectorXd* x) const {
    const int m = static_cast<int>(c.size());
    std::vector<int> active;
    VectorXd u = VectorXd::Zero(m);
    for (int iter = 0; iter < 50 * (m + 1); iter++) {
      VectorXd s = s_free_ + c + P_ * u;
      int p = -1;
      double worst = 0;
      for (int i = 0; i < m; i++) {
        if (std::find(active.begin(), active.end(), i) != active.end()) continue;
        const double v = s(i) + tol_(i);
        if (v < 0 && s(i) / tol_(i) < worst) {
          worst = s(i) / tol_(i);
          p = i;
        }
      }
      if (p < 0) {
        *x = x_free_ + HinvAt_ * u;
        return true;
      }
      double sp = s(p);
      while (true) {
        const int q = static_cast<int>(active.size());
        VectorXd r(q);
        double curvature = P_(p, p);
        if (q > 0) {
          MatrixXd Paa(q, q);
          VectorXd Pap(q);
          for (int i = 0; i < q; i++) {
            Pap(i) = P_(active[i], p);
            for (int j = 0; j < q; j++) Paa(i, j) = P_(active[i], active[j]);
          }
          r = Paa.ldlt().solve(Pap);
          curvature -= Pap.dot(r);
        }
        double t1 = std::numeric_limits<double>::infinity();
        int drop = -1;
        for (int i = 0; i < q; i++) {
          if (r(i) > 1e-12 && u(active[i]) / r(i) < t1) {
            t1 = u(active[i]) / r(i);
            drop = i;
          }
        }
        const bool independent = curvature > 1e-10 * P_(p, p);
        const double t2 = independent
                              ? -sp / curvature
                              : std::numeric_limits<double>::infinity();
        const double t = std::min(t1, t2);
        if (!std::isfinite(t)) return false;
        for (int i = 0; i < q; i++) u(active[i]) -= t * r(i);
        u(p) += t;
        if (independent) sp += t * curvature;
        if (t2 <= t1) {
          active.push_back(p);
          break;
        }
        u(active[drop]) = 0;
        active.erase(active.begin() + drop);
      }
    }
    throw GRBException("QP iteration limit");
  }

  void Branch(std::vector<int>* fixed) {
    VectorXd x;
    if (!SolveQp(NodeConstant(*fixed), &x)) return;
    const double cost = 0.5 * x.dot(H_ * x) + f_.dot(x);
    if (cost >= best_ - 1e-12 * std::abs(best_) && std::isfinite(best_)) return;

    // Look for binary values that make the relaxed solution feasible.
    std::vector<int> value = *fixed;
    const VectorXd base = A_ * x + c_;
    int branch_on = -1, first = 0;
    double largest = 1;
    for (int b = 0; b < n_bin_; b++) {
      if (value[b] >= 0) continue;
      double violation[2] = {0, 0};
      for (int i = 0; i < base.size(); i++) {
        if (G_(i, b) == 0) continue;
        for (int k = 0; k < 2; k++) {
          violation[k] = std::max(
              violation[k], -(base(i) + k * G_(i, b)) / (10 * tol_(i)));
        }
      }
      const int k = violation[1] < violation[0] ? 1 : 0;
      value[b] = k;
      if (violation[k] > largest) {
        largest = violation[k];
        branch_on = b;
        first = k;
      }
    }
    if (branch_on < 0) {
      best_ = cost;
      best_x_ = x;
      best_b_ = value;
      return;
    }
    for (int k : {first, 1 - first}) {
      (*fixed)[branch_on] = k;
      Branch(fixed);
    }
    (*fixed)[branch_on] = -1;
  }

  std::shared_ptr<grb_shim::Pool> pool_;
  std::vector<GRBLinExpr> constraints_;
  GRBQuadExpr objective_;
  std::vector<int> column_;
  int n_x_ = 0, n_bin_ = 0;
  MatrixXd H_, A_, G_, HinvAt_, P_;
  VectorXd f_, c_, x_free_, s_free_, tol_;
  double best_ = 0;
  VectorXd best_x_;
  std::vector<int> best_b_;
};
