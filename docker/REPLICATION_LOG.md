---
venue: ICRA
year: 2024
repo: Rory-WeiCheng__dairlib
url: https://github.com/Rory-WeiCheng/dairlib
commit: 9d5b41f
paper: Adaptive Contact-Implicit Model Predictive Control with Online Residual Learning
languages: C++, Python
ros: none (LCM)
upstream_docker: "none for the paper (install/bionic and install/focal Dockerfiles are only for CI)"
replication_files: Dockerfile, docker/CMakeLists.txt, docker/cartpole_c3.cc, docker/state_relay.cc, docker/shims/, docker/demo/
base_image: ubuntu:20.04
gpu_required: "no"
data: none
demo: "synthetic cart-pole with a 15 cm wrong contact distance, and ball rolling with a Franka arm in the authors' Drake simulation with a 5 mm wrong ball radius, each with and without online adaptation"
run_command: docker build -t dairlib-adaptive . && docker run --rm dairlib-adaptive
result: partial
result_detail: "Ball rolling in the authors' simulation with a 5 mm too large model radius: 573 and 599 deg around the circle in 120 s with adaptation, 0 deg without (paper, hardware: 4 circles in 315 s; fails without). This holds at commit 5eea20d, chosen after the branch's last commit b0725a3 failed (0 deg with adaptation, 2 runs). Synthetic cart-pole: contact-distance error 0.15 m reduced to 0.005 and 0.0003 m, but |x1| ends at 0.068 (criterion 0.05) and the gradient is non-zero in 93.5 % of contact samples (criterion 95 %), so the demo prints FAIL. Gurobi replaced by a free stand-in; hardware and fruit experiments not tested."
fixes: "paper code taken from branch admm_adaptive and Learning-LCS; CMake build of the needed targets on Drake v1.1.0 binaries; free exact stand-in for Gurobi; stale lcmt_ball_position.hpp shadowed; adaptive_module.py paths, Pillow and busy loop; OpenMP limited to 2 passive threads; cart-pole closed loop written from the paper (not published); ball experiment run at commit 5eea20d because the last commit b0725a3 fails it"
image_size: 3.55 GB
build_minutes: about 9 (5 with the base layers cached)
work_minutes: 90
date: "2026-12-22"
---

## Summary

Partial. The paper adds an online-learned residual to the contact model of a contact-implicit MPC (C3), so that the
controller recovers from a wrong model. Its main claim is reproduced in the authors' own simulation: with a ball radius
5 mm too large, the controller never moves the ball without adaptation and rolls it around the circle with adaptation.
That holds at commit 5eea20d of 2 September 2023; at the last commit of the branch, two days later, the adaptive
controller also never moves the ball. On the synthetic cart-pole the learner finds the 15 cm contact-distance error, but
two of the three checks written in advance are narrowly missed, so the demo prints FAIL.

The hardware experiments (Franka arm, ball, orange, lime) were not possible. Gurobi needs a licence and is replaced by
a **free stand-in** written for this replication.

## Repository

- `master` is the plain DAIR Lab library and has no code of the paper. The code is on the branch `admm_adaptive`
  (b0725a3, 2023-09-04), plus the companion repository `Rory-WeiCheng/Learning-LCS` (3914885) with the learner.
  Learning-LCS has no licence file, so it is fetched at build time and not copied here. The other branches
  (`adaptive_mpc`, `online_learning`, `admm-learning`, `admm`, `admm-reduction`) have nothing more for this paper.
- Issues are disabled upstream.
- Upstream builds with Bazel, compiles Drake a6005354 (2022-03-21) and needs Gurobi.
- Not published: the closed loop of the cart-pole example (only C3 for it, in `solvers/test/c3_test.cc`), its start
  state, wall stiffness and learner weights, and the hardware logs.

## Steps

All runs were limited to 3 CPUs, without GPU, on a shared computer: times are only indicative.

1. Found the paper's code as above. Chose the binary release Drake v1.1.0, 31 commits after the pinned one, instead of
   compiling Drake, and wrote `docker/CMakeLists.txt` for the needed targets only.
2. `docker/shims/gurobi_c++.h` implements the part of the Gurobi C++ interface that `c3_miqp.cc` uses, by exact branch
   and bound, so that file compiles unchanged. It was compared with enumeration of all 64 modes on 20 random problems:
   worst difference 3.9e-14. It was never compared with Gurobi itself.
3. Build errors fixed: `osqp.h` missing (header stub; the solver that needs it is unused); `lcmt_ball_position` has no
   member `id` (the tree holds an outdated generated header; the fresh one now comes first).
4. The first cart-pole run was stopped by hand: C3 opens threads for all cores of the computer and spins. With
   `OMP_NUM_THREADS=2 OMP_WAIT_POLICY=passive` a run takes seconds.
5. `adaptive_module.py` has absolute paths of the authors' computer (now links) and sees only pip's folder
   (`No module named 'PIL'`; Pillow is now installed with pip). Its learning thread spins while it waits; the image's
   copy sleeps 1 ms instead.

### Pass criterion (written 2026-12-22, before the first build or run)

A. Synthetic cart-pole with soft walls (paper Sec. VII-A, Fig. 3 and Fig. 4), 8 s, initial error dphi = [-0.15, 0.15]:
 A1. final residual error |r_comp - dphi| <= 0.015 m for both contacts at t = 8 s (paper: about 0);
 A2. cart position and pole angle |x1|, |x2| <= 0.05 at t = 8 s (paper: about 0);
 A3. gradient of the loss non-zero in >= 95 % of the samples where a contact happens or is predicted, and zero in all
     samples where neither happens (Fig. 3; per-sample gradient, threshold 1e-7 as in the authors' learner).
B. Franka ball rolling in the authors' Drake simulation, stand-in for the hardware experiment of Sec. VII-B, model
   radius 5 mm larger than the real one, 120 s of simulated time:
 B1. with adaptation the ball advances at least a quarter circle (the paper's "successful initiation");
 B2. with adaptation it completes at least one full circle (paper: 4 circles in 315 s, i.e. one per 79 s);
 B3. without adaptation it stays below a quarter circle (paper: fails).
PASS needs A1-A3 and B1-B3.

Learner settings fixed in advance: A uses gamma 1e-2, learning rate 1e-3, batch 10 (the paper's values for the ball),
epsilon 1 and Qd = I (not published for the cart-pole); B uses the settings of the authors'
adaptive_module.py unchanged.

### Every run

Cart-pole (A). The start state and the stiffness were changed after failed runs, each time from published values and not
by search; the criterion and the learner settings were not changed.
Before run 3, diagnostics showed that C3 cannot hold the pole from the Fig. 4 start at stiffness 100 even with the true
model, and a rough fit to the curves of Fig. 4 suggested softer walls (about 6); 10 was then taken from ref. [38].

| Run | Start and stiffness | A1 residual error (m) | A2 \|x1\|, \|x2\| at 8 s | A3 | Verdict |
|---|---|---|---|---|---|
| 1 | start of `c3_test.cc`, 100 | 0.150, 0.150 | 0.000, 0.000 | no contact at all | FAIL |
| 2 | start read from Fig. 4, 100 | 0.0001, 0.0002 at 3.7 s | the pole falls | 95.8 % | FAIL |
| 3 | start read from Fig. 4, 10 (value in the paper's ref. [38]) | 0.0046, 0.0003 | 0.068, 0.047 | 93.5 % | FAIL (A2, A3) |
| 11 (final) | as run 3 | 0.0046, 0.0003 | 0.068, 0.047 | 93.5 % | FAIL (A2, A3) |

Franka ball rolling (B), model radius 36.5 mm against the real 31.5 mm unless noted:

| Run | dairlib commit | C3 rate (Hz of simulated time) | Adaptive | No adaptation | Verdict |
|---|---|---|---|---|---|
| 4 | b0725a3, correct radius, 20 s, pace 0.2 | 944 | - | 33 deg | control |
| 5 | b0725a3 | - | - | - | crashed (Pillow), no result |
| 6 | b0725a3 | 328 to 342 | 0 deg | 0 deg | FAIL (B1, B2) |
| 7 | b0725a3, correct radius | 80 | - | 60 deg, then the ball runs away and the stand-in stops with an error at 11 s | control, failed |
| 8 | b0725a3 | 80 | 0 deg | 0 deg | FAIL (B1, B2) |
| 9 | b0725a3, correct radius | 342 | - | 525 deg | control, works |
| 10 | **5eea20d** | 332 to 339 | **573 deg** | **0 deg** | PASS |
| 11 (final) | 5eea20d | 332 to 334 | **599 deg** | **0 deg** | PASS |
| 12 (added in review) | 5eea20d, correct radius | 338 | - | 800 deg | control, works |

- Runs 7 and 8 test whether C3 is too fast here: `docker/state_relay.cc` limits it to the paper's 80 Hz. That does not
  help, so the default is again no limit, as shipped.
- In runs 6 and 8 the residual grows to about 0.15 to 0.18 and the loss drops to zero while the finger hovers above
  the ball: the learned model explains that no contact happens, and C3 no longer plans one.
- Commit 5eea20d was tried because a comment there (`examples/franka_trajectory_following/parameters.yaml`, line 85)
  says that the gait settings "work good for right and large model".
  **It was chosen after runs 6 and 8 had failed.** Only the commit changed; learner, radius error, duration and criterion
  did not. (The last commit still has that comment, in line 86, and the same gait settings.) The five commits after 5eea20d
  change the contact model (`E` and `c` in `lcs_factory_franka_cvx.cc`, "fix Anitescu's LCS Factory") and the weights
  (`G` 0.01 to 0.0005, `Q_ball_x` and `Q_ball_y` 5e5 to 8e5, `Q_ball_z` 0 to 2e4, `Q_finger` 50 to 500, `rho_scale` 3
  to 2.5); the last one is titled "kind of working new tuning". Which of these changes breaks the case was not isolated, nor was it checked with Gurobi.

## Result

| Quantity | Paper | Here |
|---|---|---|
| Cart-pole: residual error at the end | about 0 from about 5.2 s (Fig. 4) | 0.0046, 0.0003 m at 8 s, from 0.15; not reduced without adaptation |
| Cart-pole: state at 8 s | about 0 (Fig. 4) | \|x1\|, \|x2\| = 0.068, 0.047; without adaptation 0.259, 0.284 |
| Gradient non-zero when a contact happens or is predicted (Fig. 3) | always | 93.5 % of 399 samples; never without either |
| 5 mm radius error, with adaptation | rolls; 4 circles in 315 s (79 s each) on hardware | 573 and 599 deg in 120 s of simulation |
| 5 mm radius error, without adaptation | fails | 0 deg (both runs) |
| Correct radius, without adaptation | - | 800 deg in 120 s (54 s per circle) at 5eea20d; 525 deg (82 s per circle) at b0725a3 |

Output of the final run:

```
[cartpole] MIQP stand-in against enumeration of 64 modes, 20 random problems: worst cost gap or violation 3.9e-14
[cartpole] adaptive: t=8.00 s |residual error|=(0.0046, 0.0003) m |x1|=0.0683 |x2|=0.0471 (max |x1|=0.84, |x2|=0.36)
[cartpole]   t=0 s x1=+0.150 x2=+0.000 error=(+0.150, -0.150)
[cartpole]   t=1 s x1=-0.707 x2=-0.121 error=(+0.098, -0.139)
[cartpole]   t=2 s x1=+0.784 x2=+0.325 error=(+0.081, -0.073)
[cartpole]   t=3 s x1=-0.445 x2=+0.006 error=(+0.042, -0.030)
[cartpole]   t=4 s x1=+0.185 x2=+0.021 error=(-0.003, -0.001)
[cartpole]   t=5 s x1=-0.032 x2=+0.072 error=(-0.013, -0.000)
[cartpole]   t=6 s x1=+0.108 x2=-0.049 error=(+0.003, -0.000)
[cartpole]   t=7 s x1=-0.393 x2=-0.054 error=(+0.005, -0.000)
[cartpole]   t=8 s x1=+0.068 x2=+0.047 error=(+0.005, -0.000)
[cartpole] no adaptation: t=8.00 s |residual error|=(0.1500, 0.1500) m |x1|=0.2592 |x2|=0.2844 (max |x1|=0.84, |x2|=0.38)
[cartpole] gradient: non-zero in 93.5 % of the 399 contact/prediction samples, 0 non-zero without either; {'contact and prediction': 357, 'contact only': 26, 'prediction only': 16}
[cartpole] checks: {'projection': True, 'A1': True, 'A2': False, 'A3': False}
[franka] dairlib commit 5eea20d
[franka]   adaptive: t=20 s ball=(0.632, -0.107) progress 37 deg
[franka]   adaptive: t=40 s ball=(0.635, 0.064) progress 127 deg
[franka]   adaptive: t=60 s ball=(0.467, 0.028) progress 251 deg
[franka]   adaptive: t=80 s ball=(0.566, -0.069) progress 373 deg
[franka]   adaptive: t=100 s ball=(0.643, 0.055) progress 481 deg
[franka]   adaptive: t=120 s ball=(0.474, 0.045) progress 599 deg
[franka] adaptive: model radius 36.5 mm (real 31.5), 120 s simulated in 250 s; ball advanced 599 deg (max 599), radius error RMS 15.6 mm; C3 at 334 Hz of simulated time
[franka] adaptive: 2363 residual updates (20 Hz); mean end-effector/ball residual at 25/50/75/100 % of the run: 0.2007 0.2447 0.2373 0.2360
[franka]   no_adaptation: t=20 s ball=(0.550, -0.100) progress -0 deg
[franka]   no_adaptation: t=40 s ball=(0.550, -0.100) progress -0 deg
[franka]   no_adaptation: t=60 s ball=(0.550, -0.100) progress -0 deg
[franka]   no_adaptation: t=80 s ball=(0.550, -0.100) progress -0 deg
[franka]   no_adaptation: t=100 s ball=(0.550, -0.100) progress -0 deg
[franka]   no_adaptation: t=120 s ball=(0.550, -0.100) progress -0 deg
[franka] no_adaptation: model radius 36.5 mm (real 31.5), 120 s simulated in 249 s; ball advanced -0 deg (max -0), radius error RMS 0.0 mm; C3 at 332 Hz of simulated time
[franka] checks: {'complete': True, 'B1': True, 'B2': True, 'B3': True}
[demo] RESULT: FAIL {'projection': True, 'A1': True, 'A2': False, 'A3': False, 'complete': True, 'B1': True, 'B2': True, 'B3': True}
```

About the missed checks A2 and A3:

- With the **true** contact distances C3 also ends at |x1| = 0.073, so A2 is missed because of the set-up (stiffness, start
  or weights that are not published), not because of the learner.
- The samples without gradient are weak touches of one wall that the model did not predict.
- A sweep (`sweep` mode, for information) shows that stiffness 5 would meet A2 but not A1, and that at 20 or more C3
  does not keep the cart-pole near the origin. With the learning rate of 1e-3, the final
  residual error hardly depends on the learner weight epsilon from 1e-4 to 100, but |x1| does (0.07 to 0.20).

Observations in the code:

- The shipped configuration has equal radii, so it has no model error until `ball_model_radius` and
  `sphere_model.urdf` are edited.
- `c3_velocity/adaptive_module.py` of Learning-LCS uses epsilon 2e-5 (line 161) and learning rate 5e-3 (line 180), halved
  after 250, 500 and 1000 updates; the paper gives 1e-7 and 1e-3 (page 5, Sec. VII-B).
- The debug prints in `C3::Solve` (`solvers/c3.cc`, lines 155 to 159) read `zfin[i](7)` to `(9)`, out of bounds for the
  cart-pole, whose vector has 7 elements. `C3APPROX::SolveSingleProjection` (`solvers/c3_approx.cc`, line 151) returns a
  vector of size n+m+n instead of n+m+k (not used here).

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/Rory-WeiCheng__dairlib.git
cd Rory-WeiCheng__dairlib
docker build -t dairlib-adaptive .
docker run --rm dairlib-adaptive              # everything, about 10 min; exit code 1 = a check failed
docker run --rm dairlib-adaptive cartpole     # synthetic example only
docker run --rm dairlib-adaptive franka       # ball rolling only
docker run --rm -e BALL_COMMIT=b0725a3 dairlib-adaptive franka   # last commit: the ball does not move
docker run --rm -e BALL_COMMIT=b0725a3 dairlib-adaptive nominal  # correct radius, no adaptation
```

Add `-v <out>:/out -e OUT_DIR=/out`
to keep the trajectories (`<out>` must be writable by the container's user).

## Limitations / notes

- No hardware: Fig. 5, Fig. 6 and the success rates with fruits (90 %, 70 % and 50 %) were not tested. Simulation B
  only stands in for Section VII-B.
- The Gurobi stand-in solves each problem exactly; Gurobi works with tolerances and a big-M of 1e6, so its projections,
  and therefore the closed loop, can differ. It does not support active variable bounds and stops with an error there
  (seen once, in run 7, after the ball had run away).
- B was run twice at 5eea20d, with one radius error (+5 mm). Other errors and the paper's limit of 8 mm were not tested.
- The simulation runs at the shipped pace of half real time and its processes are not synchronised, so results vary with
  the load of the computer.
- The cart-pole closed loop is our reading of the paper, with a start read from a figure and a stiffness from ref. [38].

## Reviewer note (2026-12-22)

- Result `partial` confirmed. The main effect of the paper appears in the authors' simulation, but only at commit 5eea20d, which was chosen after the last commit had failed the same check twice. Two of the three checks on the synthetic example fail, its closed loop is our own reading of the paper, Gurobi is replaced by a stand-in, and the hardware experiments were not tested.
- Added control (run 12): commit 5eea20d with the **correct** radius and **without** adaptation rolls the ball 800 deg in 120 s. So at this commit the failure without adaptation (0 deg, two runs) is caused by the wrong radius, and adaptation recovers part of the lost performance (573 and 599 deg).
- Checked: the values of runs 6, 8, 9, 10 and 11 in the raw logs, and the order and dates of the two commits (2 and 4 September 2023, five commits apart).
