#!/usr/bin/env python3
"""Prepare stripped RTMDet/RTMPose ONNX graphs and compile MIGraphX (.mxr) binaries."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

RTMDET_SRC = "rtmdet_m_640-8xb32_coco-person.onnx"
RTMDET_SHA256 = "928b825f55958362eb58f343b32f3c1b933e9c3e11786d3180f65803cc516784"
RTMPOSE_SRC = "rtmpose-l_8xb32-270e_coco-wholebody-384x288.onnx"
RTMPOSE_SHA256 = "90db79b5ed3604e2ec6b72c08cf267ed48fa5177306fd5ae8a9c37c597018658"


def verify_sha256(path: Path, expected: str) -> bytes:
    data = path.read_bytes()
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}: {actual} != {expected}")
    return data


def build_rtmdet_raw_onnx(src: Path, dst: Path) -> None:
    """Slice RTMDet before ONNX NMS (nodes 0..397) and emit raw [B, 8400, 5] tensor."""
    raw_bytes = verify_sha256(src, RTMDET_SHA256)
    model = onnx.load_from_string(raw_bytes)
    graph = model.graph

    kept_nodes = list(graph.node[:398])

    used_inputs = set()
    for node in kept_nodes:
        used_inputs.update(node.input)

    kept_initializers = [
        init for init in graph.initializer if init.name in used_inputs
    ]

    reg_outputs = [graph.node[j].output[0] for j in (363, 380, 397)]
    cls_outputs = [graph.node[j].output[0] for j in (353, 370, 387)]

    extra_initializers = [
        numpy_helper.from_array(np.array([0, 4, -1], dtype=np.int64), name="raw_shape_reg"),
        numpy_helper.from_array(np.array([0, 1, -1], dtype=np.int64), name="raw_shape_cls"),
    ]
    extra_nodes = []

    reg_flat = []
    for k, name in enumerate(reg_outputs):
        out_name = f"raw_reg_flat_{k}"
        extra_nodes.append(
            helper.make_node("Reshape", [name, "raw_shape_reg"], [out_name])
        )
        reg_flat.append(out_name)

    cls_flat = []
    for k, name in enumerate(cls_outputs):
        out_name = f"raw_cls_flat_{k}"
        extra_nodes.append(
            helper.make_node("Reshape", [name, "raw_shape_cls"], [out_name])
        )
        cls_flat.append(out_name)

    extra_nodes.append(
        helper.make_node("Concat", reg_flat, ["raw_reg_cat"], axis=2)
    )
    extra_nodes.append(
        helper.make_node("Concat", cls_flat, ["raw_cls_cat"], axis=2)
    )
    extra_nodes.append(
        helper.make_node("Sigmoid", ["raw_cls_cat"], ["raw_cls_sig"])
    )
    extra_nodes.append(
        helper.make_node("Concat", ["raw_reg_cat", "raw_cls_sig"], ["raw_ncl"], axis=1)
    )
    extra_nodes.append(
        helper.make_node("Transpose", ["raw_ncl"], ["raw"], perm=[0, 2, 1])
    )

    input_info = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, ["batch", 3, 640, 640]
    )
    output_info = helper.make_tensor_value_info(
        "raw", TensorProto.FLOAT, ["batch", 8400, 5]
    )

    new_graph = helper.make_graph(
        kept_nodes + extra_nodes,
        "rtmdet_m_640_raw",
        [input_info],
        [output_info],
        initializer=kept_initializers + extra_initializers,
    )
    new_model = helper.make_model(
        new_graph,
        opset_imports=model.opset_import,
        ir_version=model.ir_version,
    )
    onnx.checker.check_model(new_model)
    dst.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(new_model, str(dst))
    print(f"Saved stripped RTMDet ONNX: {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


def build_rtmpose_split_onnx(src: Path, backbone_dst: Path, head_dst: Path) -> None:
    """Split RTMPose into backbone (nodes 0..264) and FP32 SimCC/GAU head (nodes 265..316)."""
    raw_bytes = verify_sha256(src, RTMPOSE_SHA256)
    model = onnx.load_from_string(raw_bytes)
    graph = model.graph

    bb_nodes = list(graph.node[:265])
    hd_nodes = list(graph.node[265:])
    bridge_name = graph.node[264].output[0]

    bb_inputs = {inp for n in bb_nodes for inp in n.input}
    hd_inputs = {inp for n in hd_nodes for inp in n.input}

    bb_inits = [i for i in graph.initializer if i.name in bb_inputs]
    hd_inits = [i for i in graph.initializer if i.name in hd_inputs]

    bb_in = helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, ["batch", 3, 384, 288]
    )
    bb_out = helper.make_tensor_value_info(
        bridge_name, TensorProto.FLOAT, ["batch", 133, 12, 9]
    )
    bb_graph = helper.make_graph(
        bb_nodes, "rtmpose_l_backbone", [bb_in], [bb_out], initializer=bb_inits
    )
    bb_model = helper.make_model(
        bb_graph, opset_imports=model.opset_import, ir_version=model.ir_version
    )
    onnx.checker.check_model(bb_model)
    onnx.save(bb_model, str(backbone_dst))

    hd_in = helper.make_tensor_value_info(
        bridge_name, TensorProto.FLOAT, ["batch", 133, 12, 9]
    )
    hd_out_x = helper.make_tensor_value_info(
        "simcc_x", TensorProto.FLOAT, ["batch", 133, 576]
    )
    hd_out_y = helper.make_tensor_value_info(
        "simcc_y", TensorProto.FLOAT, ["batch", 133, 768]
    )
    hd_graph = helper.make_graph(
        hd_nodes,
        "rtmpose_l_head",
        [hd_in],
        [hd_out_x, hd_out_y],
        initializer=hd_inits,
    )
    hd_model = helper.make_model(
        hd_graph, opset_imports=model.opset_import, ir_version=model.ir_version
    )
    onnx.checker.check_model(hd_model)
    onnx.save(hd_model, str(head_dst))
    print(
        f"Saved split RTMPose ONNX: {backbone_dst.name} "
        f"({backbone_dst.stat().st_size / 1e6:.1f} MB), "
        f"{head_dst.name} ({head_dst.stat().st_size / 1e6:.1f} MB)"
    )


def compile_mxr(
    onnx_path: Path,
    mxr_path: Path,
    input_name: str,
    dims: list[int],
    fp16: bool = False,
    exhaustive_tune: bool = False,
) -> None:
    cmd = [
        "migraphx-driver",
        "compile",
        "--onnx",
        str(onnx_path),
        "--gpu",
        "--input-dim",
        f"@{input_name}",
        *(str(d) for d in dims),
        "--binary",
        "-o",
        str(mxr_path),
    ]
    if fp16:
        cmd.append("--fp16")
    if exhaustive_tune:
        cmd.append("--exhaustive-tune")
    print("Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    print(f"Compiled MIGraphX: {mxr_path} ({mxr_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=root / "models/mvpose",
        help="Directory containing RTMDet and RTMPose ONNX files",
    )
    parser.add_argument(
        "--det-batches",
        type=int,
        nargs="+",
        default=[5],
        help="Batch sizes to compile for RTMDet",
    )
    parser.add_argument(
        "--pose-batches",
        type=int,
        nargs="+",
        default=[5, 10],
        help="Batch sizes to compile for RTMPose",
    )
    parser.add_argument(
        "--pose-fp16",
        action="store_true",
        help="Compile RTMPose backbone in FP16 with FP32 head (default: FP32 full graph if unset)",
    )
    parser.add_argument(
        "--det-fp16",
        action="store_true",
        help="Quantize RTMDet in FP16",
    )
    parser.add_argument(
        "--skip-compile",
        action="store_true",
        help="Only export ONNX files without running migraphx-driver",
    )
    parser.add_argument(
        "--exhaustive-tune",
        action="store_true",
        help="Pass --exhaustive-tune to migraphx-driver",
    )
    args = parser.parse_args()

    model_dir = args.model_dir
    det_raw = model_dir / "rtmdet_m_640_raw.onnx"
    build_rtmdet_raw_onnx(model_dir / RTMDET_SRC, det_raw)

    pose_src = model_dir / RTMPOSE_SRC
    verify_sha256(pose_src, RTMPOSE_SHA256)

    if args.pose_fp16:
        bb_onnx = model_dir / "rtmpose_l_backbone.onnx"
        hd_onnx = model_dir / "rtmpose_l_head.onnx"
        build_rtmpose_split_onnx(pose_src, bb_onnx, hd_onnx)

    if args.skip_compile:
        return

    for b in args.det_batches:
        suffix = "fp16" if args.det_fp16 else "fp32"
        compile_mxr(
            det_raw,
            model_dir / f"rtmdet_m_640_raw_{suffix}_b{b}.mxr",
            "input",
            [b, 3, 640, 640],
            fp16=args.det_fp16,
            exhaustive_tune=args.exhaustive_tune,
        )

    for b in args.pose_batches:
        if args.pose_fp16:
            compile_mxr(
                model_dir / "rtmpose_l_backbone.onnx",
                model_dir / f"rtmpose_l_backbone_fp16_b{b}.mxr",
                "input",
                [b, 3, 384, 288],
                fp16=True,
                exhaustive_tune=args.exhaustive_tune,
            )
            compile_mxr(
                model_dir / "rtmpose_l_head.onnx",
                model_dir / f"rtmpose_l_head_fp32_b{b}.mxr",
                "/final_layer/Conv_output_0",
                [b, 133, 12, 9],
                fp16=False,
                exhaustive_tune=args.exhaustive_tune,
            )
        else:
            compile_mxr(
                pose_src,
                model_dir / f"rtmpose_l_384x288_fp32_b{b}.mxr",
                "input",
                [b, 3, 384, 288],
                fp16=False,
                exhaustive_tune=args.exhaustive_tune,
            )


if __name__ == "__main__":
    main()
