"""Camera groups shared by the pipeline generators."""

IR_CAPTURE_CAMERAS = list(range(1, 25))
IR_PLAYBACK_CAMERAS = list(range(1, 21))

COLOR_CAMERAS = [
    {"suffix": 101, "id": 26, "address": "192.168.0.26", "master": True},
    {"suffix": 102, "id": 27, "address": "192.168.0.27", "master": False},
    {"suffix": 103, "id": 28, "address": "192.168.0.28", "master": False},
    {"suffix": 104, "id": 29, "address": "192.168.0.29", "master": False},
    {"suffix": 105, "id": 30, "address": "192.168.0.30", "master": False},
]
PANOPTIC_CAMERAS = ["00_03", "00_06", "00_12", "00_13", "00_23"]
