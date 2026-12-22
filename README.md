# stargazer

Multi-view 3D reconstruction and pose estimation system

## Install

```console
$ git clone --recurse-submodules https://github.com/yoshou/stargazer.git
$ cd stargazer && mkdir build && cd build
$ cmake .. && make -j
```

## Dependencies

* Python 3.10 or newer for pipeline generation (standard library only)
* [OpenCV](https://github.com/opencv/opencv)
* [Eigen3](https://gitlab.com/libeigen/eigen)
* [Ceres Solver](http://ceres-solver.org)
* [ONNX Runtime](https://github.com/microsoft/onnxruntime)
* [gRPC](https://github.com/grpc/grpc)
* [Vulkan SDK](https://www.lunarg.com/vulkan-sdk/)
* [GLFW](https://www.glfw.org)
* [Dear ImGui](https://github.com/ocornut/imgui)
* [GLM](https://github.com/g-truc/glm)
* [Boost](https://www.boost.org)
* [spdlog](https://github.com/gabime/spdlog)
* [cereal](https://github.com/USCiLab/cereal)
* [coalsack](https://github.com/yoshou/coalsack)

## Usage

### Generate pipeline configurations

Edit the Python definitions in [scripts/pipeline](scripts/pipeline/). Each
`gen_<name>.py` writes `config/<name>.json`. The default build, viewer and pose
stream targets generate these files automatically. Stargazer reads the JSON at
runtime. Keep local edits in the Python sources, since regeneration overwrites the
generated files. Git tracks the camera parameter files `config/parameters_color.json`
and `config/parameters_ir.json` separately.

From the repository root, generate all pipelines without a C++ build or model files.

```console
$ python3 scripts/pipeline/generate.py
```

To generate just one configuration, pass its output path to the corresponding script.

```console
$ python3 scripts/pipeline/gen_capture.py config/capture.json
```

See the [pipeline configuration reference](docs/pipeline-config.md) for the JSON format.
Run the following commands from the build directory so relative paths resolve correctly.

#### Run the GUI viewer

```console
$ ./stargazer_viewer ../config/calibration_dust3r.json -p ../config/parameters_color.json
```

#### Run a headless pipeline

```console
$ ./stargazer_pose_stream --config ../config/reconstruction_image.json --calib ../config/parameters_color.json
```

#### Run the headless gRPC server

```console
$ ./stargazer_grpc_server --headless
```

#### Control the viewer pipeline via CLI

```console
$ python3 ../scripts/pipeline_ctl.py start
$ python3 ../scripts/pipeline_ctl.py status
$ python3 ../scripts/pipeline_ctl.py stop
```
