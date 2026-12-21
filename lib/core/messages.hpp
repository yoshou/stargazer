#pragma once

#include <cereal/types/map.hpp>
#include <cereal/types/string.hpp>
#include <cereal/types/utility.hpp>
#include <cereal/types/vector.hpp>
#include <cstdint>
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>

#include "coalsack/core/graph_proc.h"
#include "coalsack/image/image_nodes.h"
#include "parameters.hpp"

namespace stargazer {

using namespace coalsack;

struct se3 {
  glm::vec3 position;
  glm::quat rotation;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(position, rotation);
  }
};

struct camera_intrinsics {
  glm::vec2 focal_length;
  glm::vec2 principal_point;
  glm::ivec2 image_size;
  struct {
    double k1, k2, p1, p2, k3;
  } distortion;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(focal_length, principal_point, image_size, distortion.k1, distortion.k2, distortion.p1,
            distortion.p2, distortion.k3);
  }
};

enum class image_data_format { UNKNOWN = 0, JPEG = 1, PNG = 2, RAW = 3 };

struct camera_image {
  std::vector<uint8_t> image_data;
  glm::ivec2 image_size;
  image_data_format format;
  camera_intrinsics intrinsics;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(image_data, image_size, format, intrinsics);
  }
};

struct inertial {
  glm::vec3 acceleration;
  glm::vec3 gyroscope;
  glm::vec3 magnetometer;
  glm::vec3 gravity;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(acceleration, gyroscope, magnetometer, gravity);
  }
};

struct float2 {
  float x;
  float y;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(x, y);
  }
};

struct float3 {
  float x;
  float y;
  float z;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(x, y, z);
  }
};

// Generic 2D bounding box
struct bbox2d_t {
  float left = 0.0f;
  float top = 0.0f;
  float right = 0.0f;
  float bottom = 0.0f;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(left, top, right, bottom);
  }
};

// Generic 2D detection result
struct detection2d_t {
  bbox2d_t bbox;
  float bbox_score = 0.0f;
  std::vector<float2> keypoints;  // (x, y) pixel coordinates
  std::vector<float> scores;      // per-keypoint confidence
  bool undistorted = false;
  bool flip_tta_body = false;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(bbox, bbox_score, keypoints, scores, undistorted, flip_tta_body);
  }
};

// Per-view 2D detection results
struct view_result_t {
  uint32_t camera_index = 0;
  std::string name;
  int64_t capture_timestamp_us = 0;
  float sync_delta_ms = 0.0f;
  bool dropped = false;
  std::vector<detection2d_t> detections;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(camera_index, name, capture_timestamp_us, sync_delta_ms, dropped, detections);
  }
};

// Multi-view correspondence (view_index, detection_index)
using detection_id_t = std::pair<size_t, size_t>;
using match_t = std::vector<detection_id_t>;

// Per-view reference with bias-corrected & occlusion-weighted 12 body joints (length 36)
struct view_detection_ref_t {
  uint32_t camera_index = 0;
  uint32_t detection_index = 0;
  bool chain_consistent = false;
  std::vector<float> corrected_body_uvs;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(camera_index, detection_index, chain_consistent, corrected_body_uvs);
  }
};

// Stateless denoised 3D hand primitive (Y-up metres, PIP/DIP flexion in degrees)
struct hand_primitive3d_t {
  std::vector<float3> landmarks;        // 21 denoised landmarks in metres
  std::vector<float> flexion_deg;       // 10 PIP/DIP flexion angles in degrees
  std::vector<float> digit_confidence;  // 5 per-digit confidences in [0, 1]
  std::vector<bool> digit_inferred;     // 5 inferred flags (confidence <= 0.22)
  bool observed = false;
  std::vector<bool> raw_valid;  // 21 raw triangulation validity flags

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(landmarks, flexion_deg, digit_confidence, digit_inferred, observed, raw_valid);
  }
};

// Frame-local 3D person candidate (intentionally carries no cross-frame track ID)
struct person_primitive3d_t {
  std::vector<view_detection_ref_t> sources;
  std::vector<float3> keypoints3d;     // Active 65 (or 133) keypoints in metres (Y-up)
  std::vector<float> keypoints_conf;   // Confidence (0.0 when invalid)
  std::vector<uint32_t> inlier_views;  // Triangulation inlier view count per keypoint
  std::vector<bool> weak_body_pairs;   // 12 weak-stereo rescue flags
  float3 pelvis_center{0.0f, 0.0f, 0.0f};
  bool body_bias_applied = false;
  hand_primitive3d_t left_hand;
  hand_primitive3d_t right_hand;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(sources, keypoints3d, keypoints_conf, inlier_views, weak_body_pairs, pelvis_center,
            body_bias_applied, left_hand, right_hand);
  }
};

// Complete reconstruction result
struct reconstruction_result_t {
  std::vector<float3> points3d;                     // Final valid 3D keypoints
  std::vector<view_result_t> views;                 // Per-view 2D detections
  std::map<std::string, coalsack::image> heatmaps;  // Per-view grayscale heatmaps (Y8_UINT)
  std::vector<match_t> matches;                     // Multi-view correspondences
  std::vector<person_primitive3d_t> persons;        // Stateless 3D/corrected-2D/hand primitives
  size_t num_keypoints = 0;
  uint64_t calibration_version = 0;

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(points3d, views, heatmaps, matches, persons, num_keypoints, calibration_version);
  }
};

using float2_list_message = frame_message<std::vector<float2>>;
using float3_list_message = frame_message<std::vector<float3>>;
using mat4_message = frame_message<glm::mat4>;
using se3_list_message = frame_message<std::vector<se3>>;
using camera_image_list_message = frame_message<std::vector<camera_image>>;
using inertial_list_message = frame_message<std::vector<inertial>>;

class camera_message : public graph_message {
  stargazer::camera_t camera;

 public:
  camera_message() : graph_message(), camera() {}

  camera_message(const stargazer::camera_t& camera) : graph_message(), camera(camera) {}

  static std::string get_type() { return "camera"; }

  stargazer::camera_t get_camera() const { return camera; }

  void set_camera(const stargazer::camera_t& value) { camera = value; }

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(camera);
  }
};

class scene_message : public graph_message {
  scene_t scene;

 public:
  scene_message() : graph_message(), scene() {}

  scene_message(const scene_t& scene) : graph_message(), scene(scene) {}

  static std::string get_type() { return "scene"; }

  scene_t get_scene() const { return scene; }

  void set_scene(const scene_t& value) { scene = value; }

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(scene);
  }
};

// Generic multi-view reconstruction result message
class reconstruction_result_message : public frame_message_base {
  reconstruction_result_t result;
  std::map<std::string, stargazer::camera_t> cameras;
  glm::mat4 axis{1.0f};

 public:
  void set_result(const reconstruction_result_t& result) { this->result = result; }
  void set_cameras(const std::map<std::string, stargazer::camera_t>& cameras) {
    this->cameras = cameras;
  }
  void set_axis(const glm::mat4& axis) { this->axis = axis; }

  const reconstruction_result_t& get_result() const { return result; }
  const std::map<std::string, stargazer::camera_t>& get_cameras() const { return cameras; }
  const glm::mat4& get_axis() const { return axis; }

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(result, cameras, axis);
  }
};

}  // namespace stargazer

COALSACK_REGISTER_MESSAGE(stargazer::float2_list_message, coalsack::frame_message_base)
COALSACK_REGISTER_MESSAGE(stargazer::float3_list_message, coalsack::frame_message_base)
COALSACK_REGISTER_MESSAGE(stargazer::mat4_message, coalsack::frame_message_base)
COALSACK_REGISTER_MESSAGE(stargazer::se3_list_message, coalsack::frame_message_base)
COALSACK_REGISTER_MESSAGE(stargazer::camera_image_list_message, coalsack::frame_message_base)
COALSACK_REGISTER_MESSAGE(stargazer::inertial_list_message, coalsack::frame_message_base)
COALSACK_REGISTER_MESSAGE(stargazer::camera_message, coalsack::graph_message)
COALSACK_REGISTER_MESSAGE(stargazer::scene_message, coalsack::graph_message)
COALSACK_REGISTER_MESSAGE(coalsack::frame_message<coalsack::object_message>,
                          coalsack::frame_message_base)
COALSACK_REGISTER_MESSAGE(stargazer::reconstruction_result_message, coalsack::frame_message_base)
