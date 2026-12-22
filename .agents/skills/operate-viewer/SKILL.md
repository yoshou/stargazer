---
name: operate-viewer
description: Launch or control the Stargazer Vulkan viewer with scripts/pipeline_ctl.py. Use to start or stop a pipeline, inspect nodes and properties, dispatch actions, or collect markers through PipelineControl.
---

# Operate the Stargazer viewer

Use a persistent Bash session at the repository root. If the user already has a viewer running, confirm its control address and inspect its status before starting another instance. Keep a user-owned viewer open unless asked to close it.

## Select the pipeline and parameters

- Check `build/stargazer_viewer`, the display and Vulkan setup, and `python3 -c 'import grpc, grpc_tools'`. Use the [build skill](../build/SKILL.md) for a missing or stale executable or generated config.
- The viewer requires both a pipeline JSON and `-p` / `--parameters`. It resolves relative database and model paths from the working directory. Launch it from `build/`.
- Inspect the top-level `pipeline` selector in the generated JSON. A file can contain several graphs, including capture and recording graphs. For a temporary selection, edit a copy and check the active graph's input and output paths.
- Choose parameters for the actual rig and recording. A calibration pipeline writes to the file passed to `-p`. See the [calibration skill](../calibrate/SKILL.md) for a working-copy workflow.

| Pipeline file under `config/` | Purpose | Typical parameter file |
| --- | --- | --- |
| `reconstruction_image.json` | RGB playback with VoxelPose or MVPose | `parameters_color.json` |
| `reconstruction_point.json` | IR marker reconstruction | `parameters_ir.json` |
| `calibration_dust3r.json`, `calibration_mast3r.json` | RGB camera poses | Writable color copy |
| `calibration_scene.json` | Scene axes, color by default | Writable copy for the selected rig |
| `capture.json`, `calibration_intrinsic.json`, `calibration_extrinsic.json` | Capture or camera calibration | Match the selected cameras |

## Launch and check readiness

The viewer's PipelineControl service defaults to `0.0.0.0:50052`. The client defaults to `localhost:50052`. Image reconstruction graphs can serve sensor data on 50052, while IR playback uses 50051 by default. Use a free control port, such as 50054 on loopback. The `-g` / `--grpc-address` option changes only PipelineControl. The `--no-grpc` flag disables it. For local-only operation, also set the active graph's `grpc_server` address to loopback in a temporary config.

Set these variables for the requested graph. The example uses IR playback.

```bash
config="$PWD/config/reconstruction_point.json"
params="$PWD/config/parameters_ir.json"
control=127.0.0.1:50054
ctl=(python3 scripts/pipeline_ctl.py --address "$control")
```

Run this launch block once per viewer. The subshell uses `exec` so the recorded PID belongs to the viewer.

```bash
viewer_log=$(mktemp)
(cd build && exec ./stargazer_viewer "$config" -p "$params" -g "$control") >"$viewer_log" 2>&1 &
viewer_pid=$!
echo "Viewer $viewer_pid, log $viewer_log"
```

Wait for `PipelineControl gRPC server listening on` with the chosen address in the new log, then run `"${ctl[@]}" status`. If the process exits, reports a bind failure, or takes too long to start, inspect the log before sending commands. In a tool that ends background jobs when a shell exits, keep the launch session alive and issue client commands from another session with the same address.

## Control the pipeline

The client generates stubs in `scripts/_grpc_stubs/` when needed. Run each command from the repository root. For a normal playback check, inspect the graph, start it, verify status and observe actual frames or playback logs.

```bash
"${ctl[@]}" list-nodes
"${ctl[@]}" list-actions
"${ctl[@]}" start
"${ctl[@]}" status
"${ctl[@]}" list-properties
```

- Use `list-properties NODE` and `get-property NODE KEY` with names returned by the client. Image values are written to a printed `/tmp/stargazer_*.jpg` path.
- Use `collect-on` and `collect-off` to control the marker gate. For scene calibration, run `collect-on` immediately after `start`.
- Use `action ACTION_ID` with an ID from `list-actions`. Check the log and output for completion. A successful dispatch only confirms the request.

## Stop only the intended session

`"${ctl[@]}" stop` pauses the pipeline and leaves the viewer open. Check `status`. To close a viewer you launched for this task, confirm the PID still belongs to that process, then run the following in the launching shell.

```bash
kill -INT "$viewer_pid"
wait "$viewer_pid"
```

For headless JSON playback, `stargazer_pose_stream --config ... --calib ...` starts the graph directly. Its sensor endpoint does not implement PipelineControl.
