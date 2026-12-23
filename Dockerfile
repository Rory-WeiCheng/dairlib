# Replication of "Adaptive Contact-Implicit Model Predictive Control with Online
# Residual Learning" (Huang, Aydinoglu, Jin, Posa; ICRA 2024).
#
# The code of the paper is on the branch admm_adaptive of this repository and in
# the companion repository Learning-LCS; both are fetched at pinned commits.
#
#   docker build -t dairlib-adaptive .
#   docker run --rm dairlib-adaptive                 # full demo (about 10 min)
#   docker run --rm dairlib-adaptive cartpole        # synthetic example only
#   docker run --rm -v <out>:/out -e OUT_DIR=/out dairlib-adaptive
#
# Differences from upstream: the needed targets are built with CMake against the
# binary release of Drake that is closest to the pinned commit (31 commits
# later), and Gurobi is replaced by docker/shims (exact branch and bound).
FROM ubuntu:20.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git cmake make g++ libgflags-dev python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL --retry 20 --retry-delay 5 --retry-connrefused -C - -o /tmp/drake.tar.gz \
      https://github.com/RobotLocomotion/drake/releases/download/v1.1.0/drake-20220328-focal.tar.gz \
    && echo "3429056ecb62fd22973de67328b667b155e872eec7c97e9a1bde39908534aae8  /tmp/drake.tar.gz" | sha256sum -c - \
    && tar xzf /tmp/drake.tar.gz -C /opt && rm /tmp/drake.tar.gz

# Run-time and header packages that Drake lists for this release
RUN apt-get update \
    && apt-get install -y --no-install-recommends $(cat /opt/drake/share/drake/setup/packages-focal.txt) \
    && rm -rf /var/lib/apt/lists/*

# --ignore-installed: adaptive_module.py sees only pip's package folder, so the
# dependencies of matplotlib must be there and not only in the Ubuntu packages.
RUN for i in 1 2 3 4 5; do pip3 install --no-cache-dir --retries 10 --ignore-installed \
      numpy==1.23.5 scipy==1.9.3 casadi==3.6.3 lcm==1.5.0 matplotlib==3.6.3 pillow==9.5.0 && break; done \
    && python3 -c 'import casadi, lcm, matplotlib.pyplot, scipy'

# Two commits of the branch: the last one (cart-pole), and the one of two days
# before (ball rolling), whose settings its authors call good for the "large model".
ARG DAIRLIB_COMMIT=b0725a31dd97d98ca6bdba4962ff7f9a8887934a
ARG DAIRLIB_BALL_COMMIT=5eea20d730dfb5051cbac1441565d9c808be88a1
ARG LEARNING_COMMIT=391488598921415282ceb7047dd6d4d9b29261b8
RUN fetch() { git init -q "$1" && cd "$1" && git remote add origin "$2" \
      && for i in 1 2 3 4 5; do git fetch -q --depth 1 origin "$3" && break; done \
      && git checkout -q FETCH_HEAD; } \
    && (fetch /opt/dairlib https://github.com/Rory-WeiCheng/dairlib.git "$DAIRLIB_COMMIT") \
    && (fetch /opt/dairlib_5eea20d https://github.com/Rory-WeiCheng/dairlib.git "$DAIRLIB_BALL_COMMIT") \
    && (fetch /opt/Learning-LCS https://github.com/Rory-WeiCheng/Learning-LCS.git "$LEARNING_COMMIT")

COPY docker/CMakeLists.txt docker/cartpole_c3.cc docker/state_relay.cc /src/
COPY docker/shims /src/shims
RUN for version in "" _5eea20d; do \
      cmake -S /src -B /tmp/build -DDAIRLIB_DIR=/opt/dairlib$version \
        -DCMAKE_PREFIX_PATH=/opt/drake -DCMAKE_INSTALL_PREFIX=/opt/adaptive_c3$version \
        -DCMAKE_INSTALL_RPATH=/opt/drake/lib \
      && cmake --build /tmp/build -j3 --target install && rm -rf /tmp/build || exit 1; \
    done

# adaptive_module.py has the authors' absolute paths, so provide those paths.
# Its learning thread spins without a pause while it waits for data; let it sleep.
RUN mkdir -p /usr/rory-workspace && ln -s /opt/Learning-LCS /usr/rory-workspace/Learning-LCS \
    && mkdir -p /opt/Learning-LCS/venv/lib/python3.8 \
    && ln -s "$(python3 -c 'import numpy, os; print(os.path.dirname(os.path.dirname(numpy.__file__)))')" \
         /opt/Learning-LCS/venv/lib/python3.8/site-packages \
    && sed -i 's/^            pass$/            time.sleep(0.001)/' /opt/Learning-LCS/c3_velocity/adaptive_module.py \
    && grep -q 'time.sleep(0.001)' /opt/Learning-LCS/c3_velocity/adaptive_module.py

# C3 uses all cores of the host by default and spins between parallel loops,
# which is very slow when the container has fewer CPUs.
ENV OMP_NUM_THREADS=2 OMP_WAIT_POLICY=passive

COPY docker/demo /opt/demo
RUN useradd -m demo
USER demo
ENTRYPOINT ["python3", "/opt/demo/run_demo.py"]
CMD ["all"]
