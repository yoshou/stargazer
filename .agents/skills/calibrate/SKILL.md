---
name: calibrate
description: Calibrate the five RGB cameras for Stargazer image reconstruction using DUSt3R and scene markers. Use to estimate camera extrinsics, recalibrate the scene axis, or verify saved calibration parameters.
---

# Calibrate RGB playback

Use the [viewer workflow](../operate-viewer/SKILL.md) to launch each graph, check readiness, and stop the viewer between stages. Start from the repository root. Run camera estimation before scene calibration because the scene graph loads the saved camera poses. For a scene-only request, use verified extrinsics for the same recording and rig.

## Prepare a working copy

The default color graphs use `data/data_20250713_1/calibrate.db`, `axis.db`, and `capture.db` for camera estimation, scene calibration, and reconstruction respectively. Check the selected graphs, camera IDs, and input files for the requested recording. The viewer reads and writes the **same** file passed via `-p`. Keep the original available for comparison.

```bash
work_dir=$(mktemp -d)
params="$work_dir/parameters_color.json"
cp config/parameters_color.json "$params"
control=127.0.0.1:50054
ctl=(python3 scripts/pipeline_ctl.py --address "$control")
```

Substitute the requested source file if it differs. Use a free control port. Keep `params` and `ctl` across launches. Set `config` for each stage and run the launch block in the viewer workflow.

## 1. Estimate camera poses

The default graph uses `models/dust3r/dust3r_512x288.onnx` and its `.onnx.data` file.

Launch with `config="$PWD/config/calibration_dust3r.json"`. Confirm `dust3r_estimate` appears in `"${ctl[@]}" list-actions`. Run `"${ctl[@]}" start` and check for `Start playback`. While synchronized images are still arriving, run the following command.

```bash
"${ctl[@]}" action dust3r_estimate
```

The action arms the estimator for an incoming frame. Look for `processing 5 cameras`, the bundle adjustment RMSE, and `emitted calibration for 5 cameras`. Playback can end before estimation finishes. Check the saved `extrin.rotation` and `extrin.translation` of cameras `000000000026` through `000000000030` for finite, plausible values. Compare with the original and investigate missing or unchanged output before continuing. Stop the pipeline and close this viewer.

## 2. Estimate the scene axis

Launch a fresh viewer with `config="$PWD/config/calibration_scene.json"` and the same `params`. Confirm the selector is `calibration_scene_color` and the action list includes `calibrate`. Start playback and immediately open the marker gate.

```bash
"${ctl[@]}" start && "${ctl[@]}" collect-on
"${ctl[@]}" status
"${ctl[@]}" list-properties color_calibration/scene_calibration
"${ctl[@]}" get-property color_calibration/scene_calibration collected.camera101
```

Check that collection is enabled and counts increase for multiple cameras (`camera101` through `camera105`). Once synchronized marker observations have accumulated, **dispatch during playback**, before `End playback`.

```bash
"${ctl[@]}" action calibrate
```

Check for `scene_calibration: Starting calibration` with a positive frame count and `Calibration complete. Axis:`. Inspect the saved `scene.axis` for a finite, nonsingular 4 by 4 transform consistent with the rig. If no observations arrived or the collection window was missed, restart this stage and check the gate and marker topics. Close this viewer after the file has been saved.

## Verify the result

Run the selected `reconstruction_image.json` graph with the calibrated copy and its matching recording. Check actual image and reconstruction outputs as well as pipeline status. Report the output path, cameras, scene frame count, and verification result.

The parameter writer serializes the entire file and may round values for unrelated cameras. When applying a requested update to a shared parameter file, transfer only the intended camera entries and scene transform. Review the diff and preserve other rigs and local changes.

## Diagnose a failed estimate

DUSt3R retries on the CPU automatically if GPU initialization fails. A `CPU session initialized` message identifies the fallback. Check for the final calibration output in either case. GPU model compilation can take several minutes.

If the viewer reports `inference failed`, keep the original error and the viewer log. Check the model path, model data, and runtime packaged for the selected backend. Do not pass the original extrinsics to stage 2 as the result of a failed estimate.
