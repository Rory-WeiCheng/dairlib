"""Demo of the replication.  Usage: run_demo.py [all|cartpole|franka|nominal|sweep]

Environment: OUT_DIR (results), SIM_SECONDS (default 120), REALTIME_RATE (0.5, as
shipped), C3_HZ (0: C3 runs as fast as it can, as shipped; 80 is the rate in the paper),
BALL_COMMIT (5eea20d, or b0725a3 for the last commit of the branch).
"""
import os
import sys
import tempfile

import cartpole
import franka


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    out_dir = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="adaptive_c3_out_")
    duration = float(os.environ.get("SIM_SECONDS", "120"))
    rate = float(os.environ.get("REALTIME_RATE", "0.5"))
    c3_rate = float(os.environ.get("C3_HZ", "0"))
    checks = {}
    with tempfile.TemporaryDirectory(prefix="adaptive_c3_") as work_dir:
        if mode in ("all", "cartpole"):
            checks.update(cartpole.run(out_dir))
        if mode in ("all", "franka"):
            checks.update(franka.run(out_dir, work_dir, duration, rate, c3_rate))
        if mode == "nominal":  # correct radius, no adaptation: for information
            franka.simulate("nominal", out_dir, work_dir, franka.RADIUS, False,
                            duration, rate, c3_rate)
        if mode == "sweep":
            cartpole.sweep()
    if checks:
        passed = all(checks.values())
        print("[demo] RESULT: {} {}".format("PASS" if passed else "FAIL", checks))
        return 0 if passed else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
