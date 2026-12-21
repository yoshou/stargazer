/// @file pose_types.hpp
/// @brief Shared constants and geometry/primitive structures for stateless multi-view pose
/// estimation.
#pragma once

#include <Eigen/Core>
#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "parameters.hpp"

namespace stargazer::mvpose {

constexpr int kNumCocoWholeBody = 133;
constexpr int kNumBodyJoints = 12;
constexpr int kNumExtraJoints = 53;
constexpr int kNumActiveKeypoints = 65;
constexpr int kNumHandLandmarks = 21;
constexpr int kNumHandDigits = 5;
constexpr int kNumHandFlexion = 10;
constexpr int kMaxPeoplePerView = 6;

// 12 body joints in RTM order:
// L_shoulder(5), L_elbow(7), L_wrist(9), L_hip(11), L_knee(13), L_ankle(15),
// R_shoulder(6), R_elbow(8), R_wrist(10), R_hip(12), R_knee(14), R_ankle(16).
constexpr std::array<int, kNumBodyJoints> kBodyRtmIndices = {5, 7, 9,  11, 13, 15,
                                                             6, 8, 10, 12, 14, 16};

// 53 extra keypoints: face (0..4), feet (17..22), left hand (91..111), right hand (112..132).
constexpr std::array<int, kNumExtraJoints> kExtraIndices = {
    0,   1,   2,   3,   4,   17,  18,  19,  20,  21,  22,  91,  92,  93,  94,  95,  96,  97,
    98,  99,  100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115,
    116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132};

// 65 active COCO-WholeBody keypoints: [0..22, 91..132].
constexpr std::array<int, kNumActiveKeypoints> kActiveKeypointIndices = {
    0,   1,   2,   3,   4,   5,   6,   7,   8,   9,   10,  11,  12,  13,  14,  15,  16,
    17,  18,  19,  20,  21,  22,  91,  92,  93,  94,  95,  96,  97,  98,  99,  100, 101,
    102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118,
    119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132};

// Map from a COCO-WholeBody 133 index to its active-65 index (-1 if excluded).
inline constexpr int wholebody_to_active65(int idx) {
  if (idx >= 0 && idx <= 22) {
    return idx;
  }
  if (idx >= 91 && idx <= 132) {
    return idx - 68;
  }
  return -1;
}

// Calibrated camera model in right-handed Y-up metres (OpenCV optical frame: X right, Y down, Z
// forward). X_cam = R * X_world + t, u_undist = fx * (X_cam.x / X_cam.z) + cx.
struct camera_model_t {
  int width = 0;
  int height = 0;
  Eigen::Matrix3d K = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d K_inv = Eigen::Matrix3d::Identity();
  Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
  Eigen::Vector3d t = Eigen::Vector3d::Zero();
  Eigen::Matrix<double, 3, 4> P = Eigen::Matrix<double, 3, 4>::Zero();
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  std::array<float, 5> dist_coeffs = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  double pixel_scale_1080 = 1.0;

  static camera_model_t from_camera_t(const stargazer::camera_t& cam) {
    camera_model_t m;
    m.width = static_cast<int>(cam.width);
    m.height = static_cast<int>(cam.height);
    m.K = Eigen::Matrix3d::Identity();
    m.K(0, 0) = cam.intrin.fx;
    m.K(1, 1) = cam.intrin.fy;
    m.K(0, 2) = cam.intrin.cx;
    m.K(1, 2) = cam.intrin.cy;
    m.K_inv = m.K.inverse();
    m.dist_coeffs = cam.intrin.coeffs;

    // GLM matrices are column-major: cam.extrin.rotation[col][row].
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        m.R(row, col) = static_cast<double>(cam.extrin.rotation[col][row]);
      }
      m.t(row) = static_cast<double>(cam.extrin.translation[row]);
    }

    // If a similarity scene axis transform was composed into extrin without normalizing out its
    // uniform scale, normalize R and t by the column norm so R is orthonormal and t is in metres.
    const double col_norm = m.R.col(0).norm();
    if (col_norm > 1e-6 && std::abs(col_norm - 1.0) > 1e-3) {
      m.R /= col_norm;
      m.t /= col_norm;
    }

    Eigen::Matrix<double, 3, 4> Rt;
    Rt.block<3, 3>(0, 0) = m.R;
    Rt.col(3) = m.t;
    m.P = m.K * Rt;
    m.center = -m.R.transpose() * m.t;
    m.pixel_scale_1080 = (m.height > 0) ? (1080.0 / static_cast<double>(m.height)) : 1.0;
    return m;
  }

  Eigen::Vector2d project(const Eigen::Vector3d& world_pt, double* out_depth = nullptr) const {
    const Eigen::Vector3d cam_pt = R * world_pt + t;
    if (out_depth) {
      *out_depth = cam_pt.z();
    }
    const double z = std::max(cam_pt.z(), 1e-3);
    return Eigen::Vector2d(K(0, 0) * (cam_pt.x() / z) + K(0, 2),
                           K(1, 1) * (cam_pt.y() / z) + K(1, 2));
  }

  Eigen::Vector3d ray_direction(const Eigen::Vector2d& uv) const {
    const Eigen::Vector3d cam_ray = K_inv * Eigen::Vector3d(uv.x(), uv.y(), 1.0);
    const Eigen::Vector3d world_dir = R.transpose() * cam_ray;
    const double n = world_dir.norm();
    return (n > 1e-12) ? Eigen::Vector3d(world_dir / n) : Eigen::Vector3d::UnitZ();
  }
};

struct hand_primitive_data_t {
  std::array<Eigen::Vector3f, kNumHandLandmarks> landmarks{};
  std::array<float, kNumHandFlexion> flexion_deg{};
  std::array<float, kNumHandDigits> digit_confidence{};
  std::array<bool, kNumHandDigits> digit_inferred{};
  bool observed = false;
  std::array<bool, kNumHandLandmarks> raw_valid{};

  hand_primitive_data_t() {
    landmarks.fill(Eigen::Vector3f::Zero());
    flexion_deg.fill(0.0f);
    digit_confidence.fill(0.0f);
    digit_inferred.fill(true);
    raw_valid.fill(false);
  }
};

struct view_detection_ref_data_t {
  uint32_t camera_index = 0;
  uint32_t detection_index = 0;
  bool chain_consistent = false;
  // Packed [u, v, effective_score] for the 12 RTM body joints after offsets.npz + self_occlusion +
  // relative_weights. Length is 36.
  std::array<float, kNumBodyJoints * 3> corrected_body_uvs{};
};

struct person_primitive_data_t {
  std::vector<view_detection_ref_data_t> sources;
  // Active 65 keypoints in metres (Y-up); invalid points have conf == 0 and NaN/zero coords.
  std::array<Eigen::Vector3f, kNumActiveKeypoints> keypoints_xyz{};
  std::array<float, kNumActiveKeypoints> keypoints_conf{};
  std::array<uint32_t, kNumActiveKeypoints> inlier_views{};
  std::array<bool, kNumBodyJoints> weak_body_pairs{};
  Eigen::Vector3f pelvis_center = Eigen::Vector3f::Zero();
  bool body_bias_applied = false;
  hand_primitive_data_t left_hand;
  hand_primitive_data_t right_hand;

  person_primitive_data_t() {
    const float nan_val = std::numeric_limits<float>::quiet_NaN();
    keypoints_xyz.fill(Eigen::Vector3f(nan_val, nan_val, nan_val));
    keypoints_conf.fill(0.0f);
    inlier_views.fill(0);
    weak_body_pairs.fill(false);
  }
};

}  // namespace stargazer::mvpose
