---
name: build
description: Configure, build, and test Stargazer CMake targets. Use for incremental builds, generated pipeline configs, CTest runs, or diagnosing compiler and linker failures.
---

# Build and test Stargazer

Run from the Stargazer repository root. Use the project's existing build directory, usually `build/`. A separate checkout such as `marionette/` has its own CMake project and cache.

## Choose the build environment

- Inspect `build/CMakeCache.txt` for `CMAKE_HOME_DIRECTORY`, `CMAKE_GENERATOR`, `CMAKE_BUILD_TYPE`, and `ENABLE_CUDA`. Reuse a matching cache. For a different source tree or GPU backend, use a separate build directory.
- Prefer the CMake Tools operations `Build_CMakeTools` and `RunCtest_CMakeTools` when available. For an unconfigured workspace, use the VS Code command `cmake.configure` if available. Check which workspace, build directory, and target the tools select.
- If an operation is unavailable or the integration cannot run it, use the corresponding CMake or CTest command below. Keep the same configuration. Address compiler, dependency, and test failures at their source.

## Configure a fresh build

The Linux example uses ROCm/HIP. For CUDA, use `-DENABLE_CUDA=ON` and set `-DCMAKE_CUDA_COMPILER` if needed. The compiler path alone does not select the backend. Check the active dev container and any workspace overrides in `.vscode/settings.json`.

```bash
cmake -S . -B build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release -DENABLE_CUDA=OFF
```

Configuration checks the DUSt3R, VoxelPose, and MVPose files listed in the root `CMakeLists.txt`. For missing models, check the exact paths and `models/download_models.py`. Preserve existing model files.

## Select targets

| Target | Purpose |
| --- | --- |
| `stargazer_viewer` | Interactive Vulkan viewer and its runtime assets |
| `stargazer_pose_stream` | Headless pipeline or pose replay server |
| `stargazer_grpc_server` | Standalone gRPC server |
| `stargazer_ir_reconstruct` | File-based IR marker reconstruction |
| `stargazer_configs` | Generate pipeline JSON from `scripts/pipeline/gen_*.py` |
| `stargazer` | Core library |
| `stargazer_voxelpose`, `stargazer_preprocess`, `stargazer_mvpose`, `stargazer_mvp` | Pose and preprocessing libraries |
| `stargazer_dust3r`, `stargazer_mast3r` | Calibration libraries |

Build the affected application when a library or header changes. For example, use `cmake --build build --target stargazer_viewer --parallel 2` for the viewer. The viewer and pose stream targets depend on `stargazer_configs`.

For persistent pipeline changes, edit the generator or shared Python module. Regeneration can overwrite generated files in `config/`. To check the generators in isolation, use Python 3.10 or newer with `python3 scripts/pipeline/generate.py --output-dir "$(mktemp -d)"`. This works without CMake or model files.

## Command-line build and tests

Choose the target and parallelism for the task. Capture large logs before filtering so a truncated output stream cannot interrupt the build or hide its exit code. This Bash example builds and runs a focused test.

```bash
(
  set -e
  target=test_dust3r_calibration
  log=$(mktemp)
  echo "Build log $log"
  cmake --build build --target "$target" --parallel 2 >"$log" 2>&1 || {
    rc=$?
    tail -n 80 "$log"
    exit "$rc"
  }
  tail -n 5 "$log"
  ctest --test-dir build -R "^${target}$" --no-tests=error --output-on-failure
)
```

Use `ctest --test-dir build -N` to discover registered tests. Build the relevant test executables before running them. For the full suite, build all required targets and omit `-R`. The `test_config` executable currently runs directly with `(cd build && ./test_config)` after building it. Check `lib/test/CMakeLists.txt` if registration changes.

Report the target, test selection, result, and any skipped or failed checks. For a failed operation, retain the log path and the first actionable error.
