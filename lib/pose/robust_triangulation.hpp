/// @file robust_triangulation.hpp
/// @brief Multi-view Cauchy-IRLS triangulation matching mocap/geometry.py.
#pragma once

#include <Eigen/Core>
#include <cstdint>
#include <vector>

#include "pose_types.hpp"

namespace stargazer::mvpose {

struct triangulated_point_t {
  Eigen::Vector3d position = Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());
  float confidence = 0.0f;
  uint32_t inlier_views = 0;
  bool valid = false;
};

// Triangulate a single 3D point from N views using all-pairs consensus initialization followed by
// 6 iterations of depth-normalized Cauchy IRLS.
// uv[v] is in camera v's undistorted pixel coordinates matching camera_model_t::K.
// score[v] is the 2D detection confidence (pass empty vector for uniform weights).
triangulated_point_t triangulate_point(const std::vector<camera_model_t>& cameras,
                                       const std::vector<Eigen::Vector2d>& uv,
                                       const std::vector<double>& score);

// Triangulate J joints from N views.
// uv_views[v][j] and score_views[v][j] hold view v, joint j observations.
std::vector<triangulated_point_t> triangulate_joints(
    const std::vector<camera_model_t>& cameras,
    const std::vector<std::vector<Eigen::Vector2d>>& uv_views,
    const std::vector<std::vector<double>>& score_views);

}  // namespace stargazer::mvpose
