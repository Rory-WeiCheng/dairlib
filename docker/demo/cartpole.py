"""Synthetic example of the paper (Sec. VII-A): cart-pole with soft walls.

The controller is the authors' C3 (C++), the residual learner is the authors'
LCS_VN class and Adam optimiser from Learning-LCS.  Only this closed loop is
new, because the authors did not release theirs.
"""
import csv
import itertools
import os
import subprocess
import sys

import numpy as np

sys.path[:0] = ["/opt/Learning-LCS", "/opt/Learning-LCS/c3_velocity"]
import casadi  # noqa: E402
import lcs.optim as optim  # noqa: E402
from lcs_class_state_dep_vel import LCS_VN  # noqa: E402

ERROR = np.array([-0.15, 0.15])  # Delta phi of the paper: c = c_hat + error
# The paper does not list the initial state.  This one is read from Fig. 4 (the
# values and slopes of x1 and x2 at t = 0).  The start in the authors' c3_test.cc,
# (0.1, 0, 0.3, 0), never touches a wall, so nothing can be learned from it.
START = np.array([0.15, 0.0, 2.1, 0.0])
# Wall stiffness (N/m).  The paper gives none and refers to its reference [38]
# (Aydinoglu et al., T-RO 2021), which uses 10; c3_test.cc has 100, with which C3
# cannot recover from this start even when it knows the true model.
STIFFNESS = 10
STEPS = 800  # 8 s at 0.01 s, as in Fig. 3 and Fig. 4
ZERO_GRADIENT = 1e-7  # threshold of the authors' learner


class C3Server:
    """Talks to the cartpole_c3 program."""

    def __init__(self, stiffness=STIFFNESS):
        self.process = subprocess.Popen(
            ["/opt/adaptive_c3/bin/cartpole_c3", str(stiffness)], stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, universal_newlines=True)

    def ask(self, *words):
        self.process.stdin.write(" ".join(str(w) for w in words) + "\n")
        self.process.stdin.flush()
        return np.array(self.process.stdout.readline().split(), dtype=float)

    def close(self):
        self.process.stdin.close()
        self.process.wait()


def split(values, shapes):
    out, start = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        out.append(values[start:start + size].reshape(shape))
        start += size
    return out


def check_projection(server, problems=20, size=6):
    """Compare the MIQP stand-in with enumeration of all contact modes."""
    worst = 0.0
    for seed in range(problems):
        reply = server.ask("project", seed, size)
        n, m, k = reply[:3].astype(int)
        nz = n + m + k
        E, F, H, c, target, z = split(
            reply[3:], [(m, n), (m, m), (m, k), (m,), (nz,), (nz,)])
        M = np.hstack([E, F, H])
        lam = np.hstack([np.zeros((m, n)), np.eye(m), np.zeros((m, k))])
        qp = casadi.conic("qp", "qpoases", {
            "h": casadi.Sparsity.dense(nz, nz),
            "a": casadi.Sparsity.dense(2 * m, nz)},
            {"printLevel": "none", "error_on_fail": False})
        best = np.inf
        for mode in itertools.product([0, 1], repeat=m):
            mode = np.array(mode)
            sol = qp(h=2 * np.eye(nz), g=-2 * target, a=np.vstack([lam, M]),
                     lba=np.concatenate([np.zeros(m), -c]),
                     uba=np.concatenate([1e6 * mode, -c + 1e6 * (1 - mode)]))
            if qp.stats()["success"]:
                best = min(best, float(sol["cost"]) + target @ target)
        slack = M @ z + c
        violation = max(-min(slack.min(), (lam @ z).min()),
                        np.max(np.minimum(np.abs(slack), np.abs(lam @ z))))
        gap = (z - target) @ (z - target) - best
        worst = max(worst, abs(gap), violation)
    return worst


def make_learner(n, m, k, gamma, epsilon):
    zeros = np.zeros
    learner = LCS_VN(
        n_state=n, n_control=k, n_lam=m, n_vel=n, F_stiffness=0.0, Q=np.eye(n),
        A_mask=zeros((n, n)), B_mask=zeros((n, k)), D_mask=zeros((n, m)),
        dyn_offset_mask=zeros(n), E_mask=zeros((m, n)), H_mask=zeros((m, k)),
        G_mask=zeros(m * (m + 1) // 2), S_mask=zeros((m, m)),
        lcp_offset_mask=np.ones(m))
    learner.diff(gamma=gamma, epsilon=epsilon)
    return learner


def simulate(server, adapt=True, start=START, guess=None, gamma=1e-2,
             epsilon=1.0, rate=1e-3, batch=10):
    reply = server.ask("params")
    n, m, k = reply[:3].astype(int)
    A, B, D, d, E, F, H, c_true, x = split(
        reply[3:], [(n, n), (n, k), (n, m), (n,), (m, n), (m, m), (m, k), (m,),
                    (n,)])
    c_hat = c_true - ERROR
    if start is not None:
        x = start.copy()
    learner = make_learner(n, m, k, gamma, epsilon)
    optimiser = optim.Adam()
    optimiser.learning_rate = rate
    theta = np.zeros(learner.n_theta)
    if guess is not None:
        theta[-m:] = guess

    def gradient(data):
        size = len(data)
        xs, us, nexts = (np.array(column) for column in zip(*data))
        return learner.step(
            batch_x=xs, batch_u=us, batch_x_next=nexts, current_theta=theta,
            batch_A=np.tile(A, size), batch_B=np.tile(B, size),
            batch_D=np.tile(D, size),
            batch_dynamic_offset=np.tile(d[:, None], size),
            batch_E=np.tile(E, size), batch_H=np.tile(H, size),
            batch_F=np.tile(F, size),
            batch_lcp_offset=np.tile(c_hat[:, None], size))

    rows, buffer = [], []
    for step in range(STEPS + 1):
        residual = theta[-m:].copy()
        reply = server.ask("step", *x, *(residual - ERROR))
        u, x_next = reply[:k], reply[k:]
        # soft contact: F is diagonal and H is zero, so the LCP is separable
        force = np.maximum(0, -(E @ x + c_true) / np.diag(F))
        predicted = np.maximum(0, -(E @ x + c_hat + residual) / np.diag(F))
        buffer = (buffer + [(x, u, x_next)])[-batch:]
        single = gradient(buffer[-1:])[1][-m:]
        rows.append(np.concatenate([
            [step * 0.01], x, u, residual - ERROR, single, force, predicted]))
        if adapt:
            theta = optimiser.step(theta, gradient(buffer)[1])
        x = x_next
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e3:
            break
    return np.array(rows)


def summary(rows):
    """A1, A2 and A3 of the pass criterion."""
    error, state = np.abs(rows[-1, 6:8]), np.abs(rows[-1, 1:3])
    gradient = np.abs(rows[:, 8:10]) > ZERO_GRADIENT
    event, predicted = rows[:, 10:12] > 0, rows[:, 12:14] > 0
    either = event | predicted
    active = gradient[either].mean() if either.any() else 0.0
    return {
        "time": rows[-1, 0], "error": error, "state": state, "active": active,
        "false_alarms": int((gradient & ~either).sum()),
        "samples": {"contact and prediction": int((event & predicted).sum()),
                    "contact only": int((event & ~predicted).sum()),
                    "prediction only": int((~event & predicted).sum())},
        "gradient": {"contact only": int((gradient & event & ~predicted).sum()),
                     "prediction only": int((gradient & ~event & predicted).sum())}}


def report(name, rows):
    s = summary(rows)
    print("[cartpole] {}: t={:.2f} s |residual error|=({:.4f}, {:.4f}) m "
          "|x1|={:.4f} |x2|={:.4f} (max |x1|={:.2f}, |x2|={:.2f})".format(
              name, s["time"], *s["error"], *s["state"],
              np.abs(rows[:, 1]).max(), np.abs(rows[:, 2]).max()), flush=True)
    return s


def run(out_dir):
    server = C3Server()
    worst = check_projection(server)
    print("[cartpole] MIQP stand-in against enumeration of 64 modes, 20 random "
          "problems: worst cost gap or violation {:.1e}".format(worst), flush=True)
    results = {}
    for name, adapt, start in (("adaptive", True, START),
                               ("no adaptation", False, START),
                               ("start of c3_test", True, None)):
        rows = simulate(server, adapt=adapt, start=start)
        results[name] = report(name, rows)
        path = os.path.join(out_dir, "cartpole_{}.csv".format(name.replace(" ", "_")))
        with open(path, "w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow("t x1 x2 dx1 dx2 u err1 err2 grad1 grad2 force1 "
                            "force2 predicted1 predicted2".split())
            writer.writerows(rows)
        if name == "adaptive":
            for t in range(0, 801, 100):
                if t < len(rows):
                    print("[cartpole]   t={:.0f} s x1={:+.3f} x2={:+.3f} error="
                          "({:+.3f}, {:+.3f})".format(rows[t, 0], *rows[t, 1:3],
                                                      *rows[t, 6:8]))
    server.close()
    s = results["adaptive"]
    print("[cartpole] gradient: non-zero in {:.1f} % of the {} contact/prediction "
          "samples, {} non-zero without either; {}".format(
              100 * s["active"], sum(s["samples"].values()), s["false_alarms"],
              s["samples"]))
    full = s["time"] >= 7.99
    checks = {
        "projection": worst < 1e-5,
        "A1": bool(full and s["error"].max() <= 0.015),
        "A2": bool(full and s["state"].max() <= 0.05),
        "A3": bool(s["active"] >= 0.95 and s["false_alarms"] == 0)}
    print("[cartpole] checks: {}".format(checks), flush=True)
    return checks


def sweep():
    """Sensitivity to the settings that the paper does not give."""
    for stiffness in (5, 10, 20, 50, 100):
        server = C3Server(stiffness)
        for name, options in (("adaptive", {}), ("no adaptation", {"adapt": False}),
                              ("true model", {"adapt": False, "guess": ERROR})):
            rows = simulate(server, **options)
            report("stiffness={} {}".format(stiffness, name), rows)
        server.close()
    server = C3Server()
    for epsilon in (1e-4, 1e-2, 1.0, 1e2):
        for rate in (5e-4, 1e-3, 2e-3, 5e-3):
            rows = simulate(server, epsilon=epsilon, rate=rate)
            report("epsilon={:g} rate={:g}".format(epsilon, rate), rows)
    server.close()
