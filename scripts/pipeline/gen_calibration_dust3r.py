import sys

from calibration_3r import calibration_config
from pipeline import Config, require_output_path


def build_config() -> Config:
    return calibration_config("dust3r", "dust3r_pose")


if __name__ == "__main__":
    build_config().to_json(require_output_path(sys.argv))
