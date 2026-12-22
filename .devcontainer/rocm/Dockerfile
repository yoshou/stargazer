FROM mcr.microsoft.com/devcontainers/cpp:1-ubuntu-24.04

ARG REINSTALL_CMAKE_VERSION_FROM_SOURCE="none"

# Optionally install the cmake for vcpkg
COPY ./reinstall-cmake.sh /tmp/

RUN if [ "${REINSTALL_CMAKE_VERSION_FROM_SOURCE}" != "none" ]; then \
    chmod +x /tmp/reinstall-cmake.sh && /tmp/reinstall-cmake.sh ${REINSTALL_CMAKE_VERSION_FROM_SOURCE}; \
    fi \
    && rm -f /tmp/reinstall-cmake.sh

# Install ROCm
RUN wget https://repo.radeon.com/rocm/rocm.gpg.key -O - | \
    gpg --dearmor | tee /etc/apt/keyrings/rocm.gpg > /dev/null

RUN cat <<EOF >> /etc/apt/sources.list.d/rocm.list
deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.1 noble main
deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/graphics/7.1/ubuntu noble main
EOF

RUN cat <<EOF >> /etc/apt/preferences.d/rocm-pin-600
Package: *
Pin: release o=repo.radeon.com
Pin-Priority: 600
EOF

RUN apt-get update && export DEBIAN_FRONTEND=noninteractive \
    && apt-get -y install --no-install-recommends rocm migraphx unzip

# Install dependencies
RUN apt-get update && export DEBIAN_FRONTEND=noninteractive \
    && apt-get -y install --no-install-recommends xxd gfortran bison python3 python3-setuptools python3-pip libarchive-dev libblas-dev liblapack-dev \
    libxinerama-dev libxcursor-dev xorg-dev libglu1-mesa-dev pkg-config clang-format \
    && pip3 install --break-system-packages grpcio grpcio-tools

RUN wget -qO- https://packages.lunarg.com/lunarg-signing-key-pub.asc | sudo tee /etc/apt/trusted.gpg.d/lunarg.asc \
    && wget -qO /etc/apt/sources.list.d/lunarg-vulkan-noble.list http://packages.lunarg.com/vulkan/lunarg-vulkan-noble.list \
    && sudo apt update \
    && sudo apt install -y vulkan-sdk mesa-vulkan-drivers

RUN update-alternatives --set c++ /usr/bin/clang++ \
    && update-alternatives --set cc /usr/bin/clang

RUN su vscode -c "${VCPKG_ROOT}/vcpkg install boost-asio boost-graph ceres opencv4[core,highgui,calib3d,contrib,jpeg,dnn] glm grpc nanoflann nlohmann-json libjpeg-turbo sqlite3 cereal spdlog glfw3 glad imgui[vulkan-binding,opengl3-binding,glfw-binding] gtest"

ENV PATH=$PATH:${VCPKG_ROOT}/installed/x64-linux
ENV PATH=$PATH:${VCPKG_ROOT}/installed/x64-linux/tools/protobuf
ENV PATH=$PATH:${VCPKG_ROOT}/installed/x64-linux/tools/grpc

# AMD ships the ROCm 7.1 runtime and MIGraphX provider in its wheel.
# Use the matching upstream release only for the C/C++ headers.
ENV ONNXRUNTIME_VERSION=1.23.1

WORKDIR /usr/local/onnxruntime/

# Preserve the provider's relative RPATH to onnxruntime_migraphx.libs.
RUN curl -fsSL --retry 3 \
    "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.1/onnxruntime_migraphx-${ONNXRUNTIME_VERSION}-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl" \
    -o /tmp/onnxruntime.whl \
    && echo "ccbbcf44b06e57d6b1f103843649a6f6c2d01ed7655133cf25cb441ccde60e35  /tmp/onnxruntime.whl" | sha256sum -c - \
    && unzip -q /tmp/onnxruntime.whl 'onnxruntime/capi/libonnxruntime*' 'onnxruntime_migraphx.libs/*' \
        onnxruntime/LICENSE onnxruntime/ThirdPartyNotices.txt \
    && ln -s onnxruntime/capi lib \
    && ln -s "libonnxruntime.so.${ONNXRUNTIME_VERSION}" lib/libonnxruntime.so.1 \
    && ln -s libonnxruntime.so.1 lib/libonnxruntime.so \
    && curl -fsSL --retry 3 \
        "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz" \
        -o /tmp/onnxruntime.tgz \
    && echo "ddb1f137cd9c662df971ae84f05f5873f0181bac9fdd99b1ea4d60362be72cb3  /tmp/onnxruntime.tgz" | sha256sum -c - \
    && tar -xzf /tmp/onnxruntime.tgz --strip-components=1 "onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}/include" \
    && ldd lib/libonnxruntime_providers_migraphx.so > /tmp/onnxruntime-deps \
    && ! grep 'not found' /tmp/onnxruntime-deps \
    && rm /tmp/onnxruntime.whl /tmp/onnxruntime.tgz /tmp/onnxruntime-deps

ENV ONNXRUNTIME_ROOT=/usr/local/onnxruntime
