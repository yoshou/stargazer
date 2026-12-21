/// @file body_bias_mlp.hpp
/// @brief Stateless 12-joint 2D bias correction MLP (offsets.npz) and geometric weighting.
#pragma once

#include <Eigen/Core>
#include <array>
#include <string>
#include <vector>

#include "pose_types.hpp"
#include "robust_triangulation.hpp"

namespace stargazer::mvpose {

class body_bias_mlp {
 public:
  static constexpr uint32_t kExpectedJoints = kNumBodyJoints;
  static constexpr uint32_t kExpectedFeatDim = 43;
  static constexpr uint32_t kExpectedOutDim = 2;

  bool load(const std::string& path);
  bool is_loaded() const { return loaded_; }

  // Single-frame spatial-only opposite-limb extrapolation for missing 12-joint body keypoints
  // (Y-up metres). Returns false if torso joints are unavailable and finite fill is impossible.
  static bool extrapolate_missing_body_joints(const std::vector<triangulated_point_t>& raw_body,
                                              std::array<Eigen::Vector3d, kNumBodyJoints>& out);

  // Predict corrected undistorted 2D pixel coordinates for all views and 12 RTM body joints.
  // pose_m is in right-handed Y-up metres; uv_views and score_views are [num_views][12].
  std::vector<std::vector<Eigen::Vector2d>> correct(
      const std::vector<camera_model_t>& cameras,
      const std::array<Eigen::Vector3d, kNumBodyJoints>& pose_m,
      const std::vector<std::vector<Eigen::Vector2d>>& uv_views,
      const std::vector<std::vector<double>>& score_views) const;

  // Compute self-occlusion factor in [0, 1] for each of the 12 body joints behind the subject's
  // own torso/head cylinders along camera ray (fit.py:self_occlusion).
  static std::array<double, kNumBodyJoints> compute_self_occlusion(
      const camera_model_t& camera, const std::array<Eigen::Vector3d, kNumBodyJoints>& pose_m);

  // Apply self-occlusion attenuation (1 - 0.5 * occ) and weak-stereo rescue weighting
  // (fit.py:relative_weights) to [num_views][12] body scores.
  static void apply_occlusion_and_relative_weights(
      const std::vector<camera_model_t>& cameras,
      const std::array<Eigen::Vector3d, kNumBodyJoints>& pose_m,
      std::vector<std::vector<double>>& io_scores,
      std::array<bool, kNumBodyJoints>& out_weak_pairs);

 private:
  struct joint_weights_t {
    Eigen::VectorXf mean;
    Eigen::VectorXf sd;
    Eigen::MatrixXf w0;  // [feat_dim, h0]
    Eigen::VectorXf b0;  // [h0]
    Eigen::MatrixXf w1;  // [h0, h1]
    Eigen::VectorXf b1;  // [h1]
    Eigen::MatrixXf w2;  // [h1, out_dim]
    Eigen::VectorXf b2;  // [out_dim]
  };

  bool loaded_ = false;
  uint32_t feat_dim_ = 0;
  uint32_t h0_ = 0;
  uint32_t h1_ = 0;
  uint32_t out_dim_ = 0;
  std::array<joint_weights_t, kNumBodyJoints> joints_;
};

}  // namespace stargazer::mvpose
