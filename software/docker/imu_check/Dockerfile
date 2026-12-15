# Build from software/docker (tinker_msgs is taken from mujoco/):
#   docker build -f imu_check/Dockerfile -t imu_check:jazzy .
ARG ROS_DISTRO=jazzy
FROM osrf/ros:${ROS_DISTRO}-desktop

ARG ROS_DISTRO=jazzy
ENV ROS_DISTRO=${ROS_DISTRO}
ENV ROS_DOMAIN_ID=5

RUN apt-get update && apt-get install -y \
    python3-pip \
    python3-colcon-common-extensions \
    python3-empy \
    python3-lark \
    python3-pyqt6 \
    python3-pyqtgraph \
    python3-scipy \
    ros-${ROS_DISTRO}-ament-cmake \
    ros-${ROS_DISTRO}-ros-workspace \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir --break-system-packages empy==3.3.4

WORKDIR /workspace

COPY mujoco/tinker_msgs /workspace/tinker_msgs
COPY imu_check/imu_plot.py /workspace/imu_plot.py

RUN . /opt/ros/${ROS_DISTRO}/setup.sh && \
    cd /workspace/tinker_msgs && \
    colcon build --symlink-install

ENV RMW_IMPLEMENTATION=rmw_fastrtps_cpp
# Qt over the X11 socket of the host: without this the window can stay black.
ENV QT_X11_NO_MITSHM=1

# Arguments of `docker run <image> ...` go to imu_plot.py, e.g. `--topic /low_level_state`.
ENTRYPOINT ["/bin/bash", "-c", "source /opt/ros/$ROS_DISTRO/setup.bash && source /workspace/tinker_msgs/install/setup.bash && exec python3 /workspace/imu_plot.py \"$@\"", "--"]
