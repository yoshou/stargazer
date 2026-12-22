"""Shared playback and camera calibration graph for DUSt3R and MASt3R."""

from cameras import COLOR_CAMERAS
from pipeline import Config, camera_id, image_properties, node, node_ref, pipeline_dict, subgraph


def calibration_config(model: str, estimator: str) -> Config:
    name = f"calibration_{model}"
    playback = subgraph(
        "playback_color_subgraph",
        db_path="../data/data_20250713_1/calibrate.db",
        width=960,
        height=540,
        fps=30,
        nodes=[
            node("load_blob", "load_blob"),
            node("decode_jpeg", "decode_jpeg", inputs={"default": "load_blob"}),
            node(
                "display_image", "image_property",
                inputs={"default": "decode_jpeg"},
                properties=image_properties(include_received=True, resource_kind="raw"),
            ),
        ],
        outputs=["decode_jpeg"],
    )
    cameras = []
    for camera in COLOR_CAMERAS:
        suffix = camera["suffix"]
        cameras.append(
            subgraph(
                f"camera{suffix}",
                extends=[playback["name"]],
                id=camera_id(camera["id"]),
                nodes=[
                    node("load_blob", topic_name=f"image_{suffix}"),
                    node("display_image", camera_name=f"camera{suffix}"),
                ],
            )
        )
    names = [camera["name"] for camera in cameras]
    nodes = [node(f"load_{c['name']}", "load_parameter", id=c["id"]) for c in cameras]
    nodes.extend([
        node(
            "approximate_time_sync", "approximate_time_sync",
            inputs={camera: node_ref(camera, "decode_jpeg") for camera in names},
            interval=33.333,
        ),
        node("estimate_action", "action", action_id=f"{model}_estimate", label="Estimate poses", icon="camera"),
        node(
            estimator, f"{model}_calibration",
            inputs={
                "default": "approximate_time_sync",
                **{f"camera.{camera}": f"load_{camera}" for camera in names},
                "estimate": "estimate_action",
            },
            model_path=f"../models/{model}/{model}_512x288.onnx",
        ),
        node("store_cameras", "store_parameter", inputs={"default": estimator}),
    ])
    calibration = subgraph(f"{name}_subgraph", subgraphs=cameras, nodes=nodes)
    instance = subgraph("calibration", extends=[calibration["name"]])
    return Config.from_dict({
        "subgraphs": [playback, calibration],
        "pipelines": {name: pipeline_dict(subgraphs=[instance])},
        "pipeline": name,
    })
