/// @file hand_denoise_mlp.hpp
/// @brief Stateless 3D hand denoiser and PIP/DIP flexion MLP (hands.npz) matching mocap/hands.py.
#pragma once

#include <Eigen/Core>
#include <array>
#include <string>
#include <vector>

#include "pose_types.hpp"
#include "robust_triangulation.hpp"

namespace stargazer::mvpose {

class hand_denoise_mlp {
 public:
  static constexpr uint32_t kExpectedInDim = 84;   // 21 * 3 palm-local coords + 21 evidence scores
  static constexpr uint32_t kExpectedOutDim = 73;  // 21 * 3 denoised coords + 10 flexion angles

  bool load(const std::string& path);
  bool is_loaded() const { return loaded_; }

  // Estimate denoised 3D hand landmarks (metres, Y-up), PIP/DIP flexion angles (degrees),
  // per-digit confidence, and inferred flags for one hand (side: 0 = left, 1 = right).
  // raw_hand has 21 triangulated landmarks (metres, Y-up).
  // uv_views[v][21] and score_views[v][21] hold per-view 2D hand keypoints & scores.
  hand_primitive_data_t estimate(int side, const std::vector<camera_model_t>& cameras,
                                 const Eigen::Vector3d& body_wrist_m,
                                 const std::vector<triangulated_point_t>& raw_hand,
                                 const std::vector<std::vector<Eigen::Vector2d>>& uv_views,
                                 const std::vector<std::vector<double>>& score_views) const;

 private:
  static Eigen::Matrix3d palm_frame(const std::array<Eigen::Vector3d, kNumHandLandmarks>& x_mm,
                                    int side);

  bool loaded_ = false;
  uint32_t in_dim_ = 0;
  uint32_t h0_ = 0;
  uint32_t h1_ = 0;
  uint32_t out_dim_ = 0;

  Eigen::VectorXf mu_;
  Eigen::VectorXf sd_;
  Eigen::VectorXf offset_;
  Eigen::VectorXf scale_;
  Eigen::MatrixXf w0_;
  Eigen::VectorXf b0_;
  Eigen::MatrixXf w1_;
  Eigen::VectorXf b1_;
  Eigen::MatrixXf w2_;
  Eigen::VectorXf b2_;
};

}  // namespace stargazer::mvpose
