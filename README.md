# MJX Aerial Manipulation (MuJoCo) + ROS Bridge

This repo runs a MuJoCo-based MPPI/MPC controller inside a Docker container (ROS 2 / Humble), and bridges state/commands to a **host ROS 1** environment (e.g., a Gazebo workspace) via a lightweight UDP bridge.

## What’s inside

- `docker-compose.yml`: starts the container `hex_lqr_container` (service `hex_lqr`) with GPU + host networking.
- `docker_ros_bridge.py`: ROS 2 node in Docker. Receives ROS 1 data over UDP and publishes controller targets back over UDP.
- `host_ros1_bridge.py`: ROS 1 node on the host. Subscribes to ROS 1 topics (odometry/targets/FT) and forwards them to Docker over UDP; republishes controller outputs back into ROS 1.

## Prerequisites

- Docker + Docker Compose
- NVIDIA GPU + NVIDIA Container Toolkit (compose uses `runtime: nvidia`)
- X11 available on host (compose mounts `/tmp/.X11-unix` and forwards `DISPLAY`)
- A **ROS 1** environment on the host (your Gazebo workspace) with a running `roscore`

## Configuration

### ROS 1 networking (important)

`docker-compose.yml` sets:

- `ROS_MASTER_URI`
- `ROS_IP`
- `ROS_HOSTNAME`

These are currently set to a specific IP address. Update them to match **your host** ROS 1 master settings (or keep them if they’re already correct for your machine/network).

### UDP ports

The bridge uses UDP on host networking:

- Host → Docker: `localhost:9091` (Docker listens on `0.0.0.0:9091`)
- Docker → Host: `localhost:9092` (Host listens on `0.0.0.0:9092`)

Make sure nothing else is using these ports.

## Usage

### 1) Start the Docker controller

From this repo root:

```bash
docker compose up -d
docker exec -it hex_lqr_container bash -lc 'export ACADOS_SOURCE_DIR=/tmp/acados; export LD_LIBRARY_PATH=/tmp/acados/lib:$LD_LIBRARY_PATH; source /opt/ros/humble/setup.bash; cd /workspace; python3 docker_ros_bridge.py'
```

Notes:
- The container name is `hex_lqr_container` (defined in `docker-compose.yml`).
- `docker_ros_bridge.py` also sets `ACADOS_SOURCE_DIR` and `LD_LIBRARY_PATH` internally, but the command above is the canonical way to run it.

### 2) Run the ROS 1 bridge on the host (Gazebo workspace)

In your host ROS 1 (Gazebo) workspace terminal:

```bash
python3 host_ros1_bridge.py
```

## ROS interfaces

### Host ROS 1 subscriptions (inputs to Docker)

`host_ros1_bridge.py` subscribes to:

- `/odometry` (`nav_msgs/Odometry`)
- `/mppi/activate` (`std_msgs/Bool`)
- `/mppi/target` (`mppi_cuda_node/Target`)
- `/ft_data_filtered` (`geometry_msgs/WrenchStamped`)

### Host ROS 1 publications (outputs from Docker)

It publishes:

- `/mpc/target` (`geometry_msgs/PoseStamped`)  
  - Published as **Euler** in `orientation.{x,y,z}` (roll, pitch, yaw); `orientation.w` is ignored.
- `/mppi_debug/target` (`geometry_msgs/PoseStamped`)  
  - Same pose, but orientation is the **quaternion** for debugging.
- `/mpc/ee_force_target` (`geometry_msgs/WrenchStamped`)

## Troubleshooting

- **Container starts but no messages flow**: verify `network_mode: host` is active (it is in `docker-compose.yml`) and that UDP ports `9091/9092` are not blocked/in use.
- **ROS master connection issues**: update `ROS_MASTER_URI` / `ROS_IP` / `ROS_HOSTNAME` in `docker-compose.yml` to match your host ROS 1 setup.
- **No display / GL errors**: ensure your host X server allows Docker access (e.g. `xhost +local:`) and that `DISPLAY` is set.
- **Velocity frame mismatch**: `host_ros1_bridge.py` has a param `~twist_is_body` (default `False`) to rotate linear velocity from body → world if your odometry provides twist in body frame.

