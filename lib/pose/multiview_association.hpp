/// @file multiview_association.hpp
/// @brief Single-frame multi-view pelvis-ray voting, Hungarian assignment, and chain consistency.
#pragma once

#include <Eigen/Core>
#include <array>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include "pose_types.hpp"
#include "robust_triangulation.hpp"

namespace stargazer::mvpose {

struct view_pose2d_t {
  // Undistorted 2D COCO-WholeBody 133 keypoints: (u, v) and confidence score.
  std::array<Eigen::Vector2d, kNumCocoWholeBody> keypoints{};
  std::array<double, kNumCocoWholeBody> scores{};
};

struct association_config_t {
  double min_hip_score = 0.22;
  double max_parallel_cos = 0.985;
  double max_ray_gap_m = 0.18;
  // Valid pelvis height range in right-handed Y-up metres (floor at Y = 0).
  double min_pelvis_y_m = 0.30;
  double max_pelvis_y_m = 1.60;
  double max_horizontal_radius_m = 2.80;
  double affinity_sigma_m = 0.10;
  double min_view_affinity = 0.30;
  double nms_radius_m = 0.38;
  double refine_max_shift_m = 0.16;
  double min_assign_score = 0.12;
  double assign_gate_m = 0.22;
  double chain_gate_m = 0.10;
  bool enable_appearance_association = false;
};

struct associated_person_t {
  Eigen::Vector3d pelvis_center = Eigen::Vector3d::Zero();
  // Detection index per camera view (-1 if unmatched in that view).
  std::vector<int> view_detection_ids;
};

// Solve rectangular linear sum assignment (minimum cost).
// Returns vector of length rows where entry r is assigned column (or -1 if rows > cols).
std::vector<int> hungarian_assign(const Eigen::MatrixXd& cost);

// Vote for 3D pelvis centers in a single synchronized frame (stateless, no temporal linking).
std::vector<Eigen::Vector3d> pelvis_proposals(
    const std::vector<camera_model_t>& cameras,
    const std::vector<std::vector<view_pose2d_t>>& view_detections,
    const association_config_t& config = {});

// Lazy NxN appearance affinity in flattened (view, detection) order. Geometry-only callers
// can omit it. Invoked at most once when explicitly enabled and people compete for detections.
using appearance_query = std::function<Eigen::MatrixXf()>;

// Single-frame multi-view association: proposals() followed by per-camera Hungarian assignment.
std::vector<associated_person_t> associate_single_frame(
    const std::vector<camera_model_t>& cameras,
    const std::vector<std::vector<view_pose2d_t>>& view_detections,
    const association_config_t& config = {}, const appearance_query& appearance = {});

// Check per-view 12-joint chain consistency against initial triangulation (bias.py:observations()).
// Sets consistent_views[v] = false and zeros filtered_scores[v] when a view fails the 100 mm gate.
void check_chain_consistency(const std::vector<camera_model_t>& cameras,
                             const std::vector<std::vector<Eigen::Vector2d>>& body_uv_views,
                             const std::vector<std::vector<double>>& body_score_views,
                             std::vector<triangulated_point_t>& out_initial_raw,
                             std::vector<std::vector<double>>& out_filtered_scores,
                             std::vector<bool>& out_consistent_views, double chain_gate_m = 0.10);

}  // namespace stargazer::mvpose
