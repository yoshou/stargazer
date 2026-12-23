/// @file rtm_inference.hpp
/// @brief Backend-agnostic interface for RTMDet-M person detection and RTMPose-L whole-body pose
/// estimation.
#pragma once

#include <array>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "pose_types.hpp"

namespace stargazer::mvpose {

struct rtm_config_t {
  std::string model_dir = "../models/mvpose";
  std::string body_offsets_path = "../models/mvpose/body_offsets_mlp.bin";
  std::string hand_denoise_path = "../models/mvpose/hand_denoise_mlp.bin";
  float det_score_threshold = 0.30f;
  float det_nms_threshold = 0.60f;
  float min_box_height_1080 = 150.0f;
  int max_people_per_view = kMaxPeoplePerView;
  bool flip_tta = true;
  bool use_fp16_det = true;
  bool undistort_crops = true;
  // Explicit GPU device indices to use (empty = auto-detect all visible devices).
  std::vector<int> gpu_devices;
};

struct det_box_t {
  // Distorted image pixel coordinates: [left, top, right, bottom].
  float left = 0.0f;
  float top = 0.0f;
  float right = 0.0f;
  float bottom = 0.0f;
  float score = 0.0f;
};

struct pose_crop_request_t {
  size_t view_index = 0;
  float roi_cx = 0.0f;
  float roi_cy = 0.0f;
  float roi_scale = 1.0f;
};

struct pose_prediction_t {
  // Undistorted pixel coordinates (matching P = K) and SimCC confidence for 133 COCO-WholeBody
  // keypoints.
  std::array<cv::Point2f, kNumCocoWholeBody> keypoints{};
  std::array<float, kNumCocoWholeBody> scores{};
  bool undistorted = true;
  bool flip_tta_body = false;
};

class rtm_inference_backend {
 public:
  virtual ~rtm_inference_backend() = default;

  // Run RTMDet-M on a synchronized batch of BGR images.
  // Returns per-view detected person bounding boxes (sorted/filtered up to max_people_per_view).
  virtual std::vector<std::vector<det_box_t>> detect(const std::vector<cv::Mat>& images) = 0;

  // Run RTMPose-L on cropped person ROIs from the given BGR images and calibrated cameras.
  // Applies fused Brown-Conrady undistortion during crop sampling when config.undistort_crops is
  // true, and optional horizontal Flip TTA on the 12 RTM body joints.
  virtual std::vector<pose_prediction_t> predict_poses(
      const std::vector<cv::Mat>& images, const std::vector<camera_model_t>& cameras,
      const std::vector<pose_crop_request_t>& requests) = 0;
};

std::unique_ptr<rtm_inference_backend> create_rtm_inference_backend(const rtm_config_t& config);

// Compute 1.25x aspect-preserving RTMPose ROI [cx, cy, scale] from a bounding box.
inline void compute_pose_roi(float left, float top, float right, float bottom, float& out_cx,
                             float& out_cy, float& out_scale) {
  constexpr float kCropWidth = 288.0f;
  constexpr float kCropHeight = 384.0f;
  out_cx = 0.5f * (left + right);
  out_cy = 0.5f * (top + bottom);
  const float w = std::max(1.0f, right - left);
  const float h = std::max(1.0f, bottom - top);
  out_scale = std::max(w / kCropWidth, h / kCropHeight) * 1.25f;
}

}  // namespace stargazer::mvpose
