# Use Ubuntu 22.04 as base image
FROM ubuntu:22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV MUJOCO_GL=egl
ENV DISPLAY=:0
# ACADOS environment variables
ENV ACADOS_SOURCE_DIR=/tmp/acados
ENV LD_LIBRARY_PATH=/tmp/acados/lib:$LD_LIBRARY_PATH
# Fix CUDA version mismatch warnings
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false
ENV XLA_PYTHON_CLIENT_MEM_FRACTION=0.6
ENV TF_CPP_MIN_LOG_LEVEL=2
ENV CUDA_FORWARD_COMPATIBILITY=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    build-essential \
    cmake \
    git \
    wget \
    curl \
    libgl1-mesa-dev \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libglfw3-dev \
    libglu1-mesa-dev \
    freeglut3-dev \
    mesa-utils \
    xvfb \
    libosmesa6-dev \
    libglfw3 \
    libglfw3-dev \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libxrandr2 \
    libxinerama1 \
    libxi6 \
    libx11-xcb1 \
    libxcb1 \
    libxcb-render0 \
    libxcb-shape0 \
    libxcb-xfixes0 \
    libxcb-keysyms1 \
    libxcb-image0 \
    libxcb-icccm4 \
    libxcb-sync1 \
    libxcb-xinerama0 \
    libxcb-randr0 \
    libxcb-render-util0 \
    libxcb-util1 \
    # CUDA forward compatibility packages
    nvidia-cuda-toolkit \
    # ACADOS dependencies
    libblas-dev \
    liblapack-dev \
    libopenblas-dev \
    && rm -rf /var/lib/apt/lists/*

# Install ROS 2 Humble
RUN apt-get update && apt-get install -y \
    software-properties-common \
    curl \
    gnupg2 \
    lsb-release \
    && curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" | tee /etc/apt/sources.list.d/ros2.list > /dev/null \
    && apt-get update && apt-get install -y \
    ros-humble-ros-base \
    ros-humble-geometry-msgs \
    ros-humble-nav-msgs \
    ros-humble-std-msgs \
    ros-humble-tf2-ros \
    ros-humble-tf2-geometry-msgs \
    python3-rosdep \
    && rm -rf /var/lib/apt/lists/*

# Initialize rosdep
RUN rosdep init && rosdep update

# Setup ROS 2 environment
RUN echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc

# =============================================================================
# ACADOS MANUAL INSTALLATION STEPS
# =============================================================================
# Step 1: Clone ACADOS repository with all submodules
# This ensures we get all external dependencies (qpoases, osqp, hpipm)
RUN cd /tmp && \
    echo "🔧 Step 1: Cloning ACADOS repository with submodules..." && \
    git clone --recursive https://github.com/acados/acados.git && \
    cd acados && \
    echo "📋 Step 2: Checking out stable version v0.2.2..." && \
    git checkout v0.2.2 && \
    echo "🔄 Step 3: Updating submodules to ensure all dependencies..." && \
    git submodule update --init --recursive && \
    echo "✅ ACADOS repository prepared successfully"

# Step 4: Build ACADOS with specific solvers
# We enable QPOASES, OSQP, and HPIPM solvers for optimal performance
RUN cd /tmp/acados && \
    echo "🔨 Step 4: Building ACADOS with solvers..." && \
    mkdir -p build && \
    cd build && \
    echo "   - Enabling QPOASES solver (fast QP solver)" && \
    echo "   - Enabling OSQP solver (robust QP solver)" && \
    echo "   - Enabling HPIPM solver (high-performance interior point)" && \
    cmake -DACADOS_WITH_QPOASES=ON -DACADOS_WITH_OSQP=ON -DACADOS_WITH_HPIPM=ON .. && \
    echo "🔨 Step 5: Compiling ACADOS (this may take a few minutes)..." && \
    make -j4 && \
    echo "📦 Step 6: Installing ACADOS system-wide..." && \
    make install && \
    echo "✅ ACADOS core library installed successfully"

# Step 7: Install Python interface (acados_template)
# This provides the Python API for ACADOS
RUN cd /tmp/acados/interfaces/acados_template && \
    echo "🐍 Step 7: Installing Python interface (acados_template)..." && \
    echo "   - Installing in editable mode for development" && \
    pip3 install -e . && \
    echo "✅ ACADOS Python interface installed successfully"

# Step 8: Set up environment variables for ACADOS
# These help Python find the ACADOS libraries at runtime
ENV ACADOS_SOURCE_DIR=/tmp/acados
ENV LD_LIBRARY_PATH=/tmp/acados/lib:$LD_LIBRARY_PATH

# Step 9: Verify installation
RUN echo "🔍 Step 9: Verifying ACADOS installation..." && \
    python3 -c "import acados_template; print('✅ ACADOS Python interface imported successfully')" && \
    ls -la /tmp/acados/lib/ && \
    echo "✅ ACADOS shared libraries found" && \
    echo "✅ ACADOS installation completed successfully!"

# =============================================================================
# END ACADOS INSTALLATION
# =============================================================================

# Set working directory
WORKDIR /workspace

# Don't copy the workspace - it will be mounted at runtime

# Install heavy Python dependencies first (these change less frequently)
RUN pip3 install --no-cache-dir \
    numpy \
    torch \
    torchvision \
    torchaudio \
    scikit-learn \
    scipy \
    opencv-python

# Install lighter dependencies from requirements.txt (these change more frequently)
COPY requirements.txt /workspace/
RUN pip3 install --no-cache-dir -r requirements.txt

# Set up display for headless rendering
RUN echo 'export DISPLAY=:0' >> ~/.bashrc

# Set the default command to bash for interactive use
CMD ["/bin/bash"]
