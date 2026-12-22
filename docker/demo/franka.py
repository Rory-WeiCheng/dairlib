"""Ball rolling with a Franka arm in the authors' Drake simulation.

Starts the processes of examples/franka_trajectory_following/procman_script_c3.pmd
(group "7.[SIM] C3") without the visualizer, with a ball model whose radius
differs from the real one, and follows them over LCM.
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, "/opt/Learning-LCS")
import lcm  # noqa: E402
from lcm_types.lcm_adaptive import (  # noqa: E402
    lcmt_c3, lcmt_lcs, lcmt_robot_output, lcmt_visual)

# 5eea20d (2 Sep 2023, default) or b0725a3 (last commit of the branch, 4 Sep 2023)
VERSION = os.environ.get("BALL_COMMIT", "5eea20d")
SUFFIX = {"5eea20d": "_5eea20d", "b0725a3": ""}[VERSION]
BIN = "/opt/adaptive_c3" + SUFFIX + "/bin/"
EXAMPLE = "examples/franka_trajectory_following"
RADIUS = 0.0315  # real ball, as shipped
CENTRE = np.array([0.55, 0.0])
SETTLING = 2.0  # stabilize_time1 + move_time + stabilize_time2


def make_workspace(root, model_radius, realtime_rate):
    """Copy the example and change only the model radius and the pace."""
    target = os.path.join(root, EXAMPLE)
    shutil.copytree(os.path.join("/opt/dairlib" + SUFFIX, EXAMPLE), target)

    def edit(name, pattern, value):
        path = os.path.join(target, name)
        with open(path) as stream:
            text, count = re.subn(pattern, r"\g<1>" + str(value), stream.read())
        if count != 1:
            raise RuntimeError("{}: {} matches of {}".format(name, count, pattern))
        with open(path, "w") as stream:
            stream.write(text)

    edit("parameters.yaml", r"(?m)^(ball_model_radius: )[\d.]+", model_radius)
    edit("parameters.yaml", r"(?m)^(realtime_rate: )[\d.]+", realtime_rate)
    edit("robot_properties_fingers/urdf/sphere_model.urdf",
         r'(<sphere radius=")[\d.]+', model_radius)


def zero_residual():
    msg = lcmt_lcs()
    msg.num_state, msg.num_velocity, msg.num_control, msg.num_lambda = 19, 9, 3, 8
    msg.A, msg.B, msg.D = np.zeros((9, 19)), np.zeros((9, 3)), np.zeros((9, 8))
    msg.d, msg.c = np.zeros(9), np.zeros(8)
    msg.E, msg.F, msg.H = np.zeros((8, 19)), np.zeros((8, 8)), np.zeros((8, 3))
    return msg.encode()


class Recorder:
    def __init__(self):
        self.lc = lcm.LCM()
        self.ball, self.residual, self.loss, self.control = [], [], [], []
        self.count = 0
        self.subscriptions = [
            self.lc.subscribe("FRANKA_OUTPUT", self.on_state),
            self.lc.subscribe("RESIDUAL_LCS", self.on_residual),
            self.lc.subscribe("DATA_CHECKING", self.on_check),
            self.lc.subscribe("CONTROLLER_INPUT", self.on_control)]

    def on_state(self, _, data):
        self.count += 1
        if self.count % 20 == 1:  # 100 Hz of the 2 kHz stream
            msg = lcmt_robot_output.decode(data)
            self.ball.append((msg.utime * 1e-6,) + tuple(msg.position[11:14]))

    def on_residual(self, _, data):
        msg = lcmt_lcs.decode(data)
        self.residual.append((msg.utime * 1e-6,) + tuple(np.ravel(msg.c)))

    def on_check(self, _, data):
        msg = lcmt_visual.decode(data)
        self.loss.append((msg.utime * 1e-6, msg.total_loss, msg.dyn_loss,
                          msg.lcp_loss))

    def on_control(self, _, data):
        msg = lcmt_c3.decode(data)
        self.control.append((msg.utime * 1e-6,) + tuple(msg.data))


def progress(ball):
    """Angle travelled in the commanded direction (degrees)."""
    x, y = ball[:, 1] - CENTRE[0], ball[:, 2] - CENTRE[1]
    angle = np.unwrap(np.arctan2(x, y))  # convention of c3_controller_franka.cc
    return -np.degrees(angle - angle[0])  # lead_angle is negative


def simulate(name, out_dir, work_dir, model_radius, adapt, duration, rate,
             c3_rate):
    root = os.path.join(work_dir, name)
    make_workspace(root, model_radius, rate)
    recorder = Recorder()
    processes, logs = [], []

    def start(command):
        label = os.path.basename(command[command[0] == "python3"])
        log = open(os.path.join(work_dir, "{}_{}.log".format(name, label)), "w")
        logs.append(log)
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MPLBACKEND="Agg")
        processes.append((label, subprocess.Popen(
            command, cwd=root, stdout=log, stderr=subprocess.STDOUT, env=env)))

    start_wall = time.time()
    try:
        for program in ("lcm_control_demo", "run_c3_impedance_experiment",
                        "run_state_estimator", "lcm_data_generator"):
            start([BIN + program])
        start([BIN + "state_relay", str(c3_rate)])
        if adapt:
            start(["python3", "/opt/Learning-LCS/c3_velocity/adaptive_module.py"])
        time.sleep(8)
        for _ in range(5):  # the controller needs a residual before its first step
            recorder.lc.publish("RESIDUAL_LCS", zero_residual())
            time.sleep(0.2)
        start([BIN + "simulate_franka_lcm"])
        next_note = 20.0
        while not recorder.ball or recorder.ball[-1][0] < duration:
            recorder.lc.handle_timeout(1000)
            stopped = [label for label, p in processes if p.poll() is not None]
            if stopped:
                print("[franka] {}: {} stopped".format(name, stopped), flush=True)
                for label in stopped:
                    path = os.path.join(work_dir, "{}_{}.log".format(name, label))
                    with open(path, errors="replace") as stream:
                        print("".join(stream.readlines()[-15:]), flush=True)
                break
            if time.time() - start_wall > 60 + 4 * duration / rate:
                print("[franka] {}: wall-clock limit".format(name), flush=True)
                break
            if recorder.ball and recorder.ball[-1][0] >= next_note:
                ball = np.array(recorder.ball)
                print("[franka]   {}: t={:.0f} s ball=({:.3f}, {:.3f}) progress "
                      "{:.0f} deg".format(name, ball[-1, 0], ball[-1, 1], ball[-1, 2],
                                          progress(ball)[-1]), flush=True)
                next_note += 20.0
    finally:
        for _, process in processes:
            process.send_signal(signal.SIGKILL)
        for _, process in processes:
            process.wait()
        for log in logs:
            log.close()

    if not recorder.ball:
        return {"time": 0.0, "best": 0.0, "final": 0.0}
    ball = np.array(recorder.ball)
    residual = np.array(recorder.residual)
    control = np.array(recorder.control)
    np.savez_compressed(os.path.join(out_dir, "franka_{}.npz".format(name)),
                        ball=ball, residual=residual, loss=np.array(recorder.loss),
                        control=control)
    angle = progress(ball)
    simulated = ball[-1, 0]
    result = {"time": simulated, "best": angle.max(), "final": angle[-1]}
    radius = np.hypot(ball[:, 1] - CENTRE[0], ball[:, 2] - CENTRE[1])
    rolling = ball[:, 0] > SETTLING
    print("[franka] {}: model radius {:.1f} mm (real {:.1f}), {:.0f} s simulated in "
          "{:.0f} s; ball advanced {:.0f} deg (max {:.0f}), radius error RMS "
          "{:.1f} mm; C3 at {:.0f} Hz of simulated time".format(
              name, 1e3 * model_radius, 1e3 * RADIUS, simulated,
              time.time() - start_wall, angle[-1], angle.max(),
              1e3 * np.sqrt(np.mean((radius[rolling] - 0.1) ** 2)),
              len(control) / simulated), flush=True)
    if adapt and len(residual):
        mean = residual[:, 1:5].mean(axis=1)
        print("[franka] {}: {} residual updates ({:.0f} Hz); mean end-effector/ball "
              "residual at 25/50/75/100 % of the run: {}".format(
                  name, len(residual), len(residual) / simulated,
                  " ".join("{:.4f}".format(mean[int(f * (len(mean) - 1))])
                           for f in (0.25, 0.5, 0.75, 1.0))), flush=True)
    return result


def run(out_dir, work_dir, duration, rate, c3_rate):
    print("[franka] dairlib commit", VERSION, flush=True)
    big = RADIUS + 0.005
    adaptive = simulate("adaptive", out_dir, work_dir, big, True, duration, rate,
                        c3_rate)
    fixed = simulate("no_adaptation", out_dir, work_dir, big, False, duration, rate,
                     c3_rate)
    complete = min(adaptive["time"], fixed["time"]) >= duration - 0.1
    checks = {"complete": complete, "B1": bool(adaptive["best"] >= 90),
              "B2": bool(adaptive["best"] >= 360),
              "B3": bool(complete and fixed["best"] < 90)}
    print("[franka] checks: {}".format(checks), flush=True)
    return checks
