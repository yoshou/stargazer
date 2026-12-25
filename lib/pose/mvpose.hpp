#pragma once

#include <array>
#include <cereal/types/utility.hpp>
#include <cereal/types/vector.hpp>
#include <glm/glm.hpp>
#include <memory>
#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <vector>

#include "body_bias_mlp.hpp"
#include "hand_denoise_mlp.hpp"
#include "multiview_association.hpp"
#include "parameters.hpp"
#include "pose_types.hpp"
#include "rtm_inference.hpp"

namespace stargazer::mvpose {

struct roi_data {
  std::array<double, 2> scale;
  double rotation;
  std::array<double, 2> center;
};

struct mvpose_pose2d {
  cv::Rect2f bbox;
  float bbox_score = -1.0f;
  // Undistorted 2D keypoints (65 active keypoints by default, or 133 when full layout selected).
  std::vector<cv::Point2f> joints;
  std::vector<float> scores;
  bool undistorted = true;
  bool flip_tta_body = false;
};

struct mvpose_view_result {
  std::vector<mvpose_pose2d> poses;
};

using mvpose_pose_id_t = std::pair<size_t, size_t>;  // (view_index, pose_index_in_view)
using mvpose_match_t = std::vector<mvpose_pose_id_t>;

struct mvpose_inference_result {
  // Legacy flat valid 3D keypoints across all detected people (Y-up metres).
  std::vector<glm::vec3> points3d;
  // Per-view undistorted 2D detections (all people up to MAX_PEOPLE).
  std::vector<mvpose_view_result> views;
  // Single-frame multi-view correspondences matching persons[p].
  std::vector<mvpose_match_t> matched_list;
  // Full stateless 3D + corrected-2D + denoised hand primitives per frame-local candidate.
  std::vector<person_primitive_data_t> persons;
  size_t num_joints = kNumActiveKeypoints;
};

class associator;

class mvpose {
  rtm_config_t config_;
  association_config_t assoc_config_;
  std::unique_ptr<rtm_inference_backend> backend_;
  std::unique_ptr<associator> associator_;
  body_bias_mlp body_bias_;
  hand_denoise_mlp hand_denoise_;
  bool initialized_ = false;

  void ensure_initialized();

 public:
  mvpose();
  explicit mvpose(const rtm_config_t& config, const association_config_t& assoc_config = {});
  ~mvpose();

  // Eagerly load GPU models so first-frame latency is bounded.
  void warmup() { ensure_initialized(); }

  // Stateless inference from raw BGR images and calibrated cameras (Y-up metres).
  std::vector<glm::vec3> inference(const std::vector<cv::Mat>& images_list,
                                   const std::vector<stargazer::camera_t>& cameras_list);

  // Full stateless inference producing both per-view 2D detections and per-person 3D/hand
  // primitives.
  mvpose_inference_result inference_with_matches(
      const std::vector<cv::Mat>& images_list,
      const std::vector<stargazer::camera_t>& cameras_list);

  // Run only the geometry + MLP primitive assembly stage from pre-computed undistorted 2D
  // detections (useful for unit tests and deterministic replay verification).
  mvpose_inference_result reconstruct_from_detections(
      const std::vector<camera_model_t>& cameras,
      const std::vector<std::vector<view_pose2d_t>>& view_detections,
      const std::vector<std::vector<det_box_t>>& view_boxes = {},
      const appearance_query& appearance = {});
};

}  // namespace stargazer::mvpose
