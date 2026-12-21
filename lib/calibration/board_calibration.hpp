/// @file board_calibration.hpp
/// @brief Metric multi-camera calibration using a rigid asymmetric 2x9 circle grid with
///        simultaneous lens and extrinsic Schur-complement bundle adjustment.
#pragma once

#include <Eigen/Core>
#include <array>
#include <string>
#include <vector>

#include "parameters.hpp"

namespace stargazer::calibration {

constexpr int kBoardPoints = 18;  // 2x9 asymmetric circle grid

struct board_observation_track_t {
  // Timestamps in milliseconds for each detected 18-point board frame.
  std::vector<double> timestamps_ms;
  // Observed 2D pixel coordinates [frame][18].
  std::vector<std::array<Eigen::Vector2d, kBoardPoints>> points;
};

struct relative_rotation_prior_t {
  int cam_i = 0;
  int cam_j = 0;
  // Relative rotation R_j * R_i^T (mapping cam_i optical frame to cam_j optical frame).
  Eigen::Matrix3d rel_rot = Eigen::Matrix3d::Identity();
  double weight = 1.0;
};

struct board_calibration_config_t {
  int image_width = 960;
  int image_height = 540;
  double half_pitch_mm = 18.25;
  double sample_interval_ms = 1000.0 / 30.0;
  double max_interp_gap_ms = 75.0;
  int ba_iterations = 36;
};

struct board_camera_result_t {
  std::string name;
  camera_t camera;  // Right-handed Y-up metres (floor Y = 0).
  double held_out_median_px = 0.0;
  double held_out_p95_px = 0.0;
  int held_out_frames = 0;
};

struct board_calibration_result_t {
  std::vector<board_camera_result_t> cameras;
  int train_frames = 0;
  int validation_frames = 0;
  bool converged = false;
};

// Return centered 2x9 asymmetric circle grid coordinates in millimetres on the floor plane Y = 0.
// Uses Panoptic Y-down board convention internally during BA; output cameras are converted to
// Stargazer's right-handed Y-up metres convention.
std::array<Eigen::Vector3d, kBoardPoints> make_asymmetric_board_mm(double half_pitch_mm = 18.25);

// Resolve planar IPPE two-solution ambiguity per camera using relative rotation priors (e.g., from
// DUSt3R/MASt3R) and focal length estimates.
bool initialize_board_poses_ippe(
    const std::vector<double>& focal_estimates,
    const std::vector<std::array<Eigen::Vector2d, kBoardPoints>>& axis_obs,
    const std::vector<relative_rotation_prior_t>& relative_priors,
    const board_calibration_config_t& config, std::vector<Eigen::Matrix3d>& out_rot,
    std::vector<Eigen::Vector3d>& out_t_mm, std::vector<Eigen::Matrix<double, 8, 1>>& out_lens);

// Run metric moving-board Schur-complement Gauss-Newton bundle adjustment refining camera poses,
// intrinsics, and distortion (k1, k2, p1, p2).
board_calibration_result_t calibrate_cameras_from_board(
    const std::vector<std::string>& camera_names, const std::vector<double>& focal_estimates,
    const std::vector<std::array<Eigen::Vector2d, kBoardPoints>>& axis_obs,
    const std::vector<board_observation_track_t>& moving_tracks,
    const std::vector<relative_rotation_prior_t>& relative_priors,
    const board_calibration_config_t& config = {});

}  // namespace stargazer::calibration
