/// @file mvpose_reconstruct_node.hpp
/// @brief MVPose multi-view human pose reconstruction node.
/// @ingroup reconstruction_nodes
#pragma once

#include <atomic>
#include <cmath>
#include <glm/glm.hpp>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#include "coalsack/core/graph_proc.h"
#include "coalsack/image/graph_proc_cv.h"
#include "coalsack/tensor/graph_proc_tensor.h"
#include "image_reconstruct_node.hpp"
#include "messages.hpp"
#include "mvpose.hpp"
#include "parameters.hpp"

namespace stargazer {

using namespace coalsack;

/// @brief Multi-view human pose estimation using stateless RTMDet-M, RTMPose-L, and static MLP
///        detector debiasing.
/// @details Processes synchronised multi-camera image frames. Camera calibration is kept
///          up-to-date via @b "cameras", @b "axis", and @b "camera.*" inputs. On each synchronized
///          image batch (at least 2 valid views) the node runs single-frame 2D detection,
///          undistorted crop pose estimation with Flip TTA, pelvis-ray association, body 2D bias
///          debiasing, Cauchy-IRLS triangulation, and 3D hand denoising, emitting a
///          `reconstruction_result_message` with both per-view 2D detections and per-person 3D/hand
///          primitives on @b "default".
///
/// @par Inputs
/// - @b "cameras"  — `object_message` — bulk camera parameter update
/// - @b "axis"     — `object_message` — scene coordinate axis
/// - @b "camera.*" — `object_message` — per-camera parameter update
/// - @b "default"  — `frame_message<object_message>` — named image frames per camera
///
/// @par Outputs
/// - @b "default" — `reconstruction_result_message` — 2D detections, 3D pose, and hand primitives
///
/// @par Properties
/// - `model_dir` (`std::string`, default `"../models/mvpose"`) — directory containing compiled
///   RTMDet/RTMPose models
/// - `flip_tta` (`bool`, default `true`) — enable horizontal Flip TTA on the 12 body joints
/// - `undistort_crops` (`bool`, default `true`) — undistort RTMPose crops on GPU
/// - `enable_appearance_association` (`bool`, default `false`) — use appearance features to
///   disambiguate competing pelvis matches across views
///
/// @see mvp_reconstruct_node, voxelpose_reconstruct_node, image_reconstruct_node
class mvpose_reconstruct_node : public image_reconstruct_node {
  mutable std::mutex cameras_mtx;
  std::map<std::string, camera_t> cameras;
  mutable std::mutex axis_mtx;
  glm::mat4 axis{1.0f};
  std::atomic<uint64_t> calibration_version{1};
  graph_edge_ptr output;

  stargazer::mvpose::rtm_config_t rtm_config;
  stargazer::mvpose::association_config_t assoc_config;
  std::unique_ptr<stargazer::mvpose::mvpose> pose_estimator;

  static hand_primitive3d_t convert_hand(const stargazer::mvpose::hand_primitive_data_t& src) {
    hand_primitive3d_t dst;
    dst.observed = src.observed;
    dst.landmarks.reserve(src.landmarks.size());
    for (const auto& lm : src.landmarks) {
      dst.landmarks.push_back({lm.x(), lm.y(), lm.z()});
    }
    dst.flexion_deg.assign(src.flexion_deg.begin(), src.flexion_deg.end());
    dst.digit_confidence.assign(src.digit_confidence.begin(), src.digit_confidence.end());
    dst.digit_inferred.assign(src.digit_inferred.begin(), src.digit_inferred.end());
    dst.raw_valid.assign(src.raw_valid.begin(), src.raw_valid.end());
    return dst;
  }

  static camera_t apply_scene_axis(const camera_t& src_camera, const glm::mat4& axis) {
    camera_t camera = src_camera;
    const auto camera_pose = src_camera.extrin.transform_matrix() * glm::inverse(axis);

    glm::mat3 rot;
    for (int col = 0; col < 3; ++col) {
      for (int row = 0; row < 3; ++row) {
        rot[col][row] = camera_pose[col][row];
      }
    }
    glm::vec3 trans(camera_pose[3][0], camera_pose[3][1], camera_pose[3][2]);

    // Normalize uniform scale if scene axis carries a similarity scale factor.
    const float col_norm = glm::length(rot[0]);
    if (col_norm > 1e-6f && std::abs(col_norm - 1.0f) > 1e-3f) {
      rot /= col_norm;
      trans /= col_norm;
    }

    camera.extrin.rotation = rot;
    camera.extrin.translation = trans;
    return camera;
  }

 public:
  mvpose_reconstruct_node()
      : image_reconstruct_node(),
        cameras(),
        axis(1.0f),
        output(std::make_shared<graph_edge>(this)) {
    set_output(output);
  }

  void set_model_dir(const std::string& dir) {
    rtm_config.model_dir = dir;
    rtm_config.body_offsets_path = dir + "/body_offsets_mlp.bin";
    rtm_config.hand_denoise_path = dir + "/hand_denoise_mlp.bin";
  }

  void set_flip_tta(bool value) { rtm_config.flip_tta = value; }
  void set_undistort_crops(bool value) { rtm_config.undistort_crops = value; }
  void set_enable_appearance_association(bool value) {
    assoc_config.enable_appearance_association = value;
  }
  void set_gpu_devices(std::vector<int> devices) { rtm_config.gpu_devices = std::move(devices); }
  void set_min_pelvis_y_m(double value) { assoc_config.min_pelvis_y_m = value; }
  void set_max_pelvis_y_m(double value) { assoc_config.max_pelvis_y_m = value; }
  void set_max_horizontal_radius_m(double value) { assoc_config.max_horizontal_radius_m = value; }

  virtual std::string get_proc_name() const override { return "mvpose_reconstruct"; }

  virtual void initialize() override {
    if (!pose_estimator) {
      pose_estimator = std::make_unique<stargazer::mvpose::mvpose>(rtm_config, assoc_config);
    }
    pose_estimator->warmup();
  }

  virtual std::optional<coalsack::property_value> get_property(
      const std::string& key) const override {
    if (key == "axis") {
      std::lock_guard lock(axis_mtx);
      coalsack::mat4 result;
      for (int i = 0; i < 16; ++i) result.data[i] = (&axis[0][0])[i];
      return result;
    }
    static constexpr std::string_view camera_prefix = "camera.";
    if (key.rfind(camera_prefix.data(), 0) == 0) {
      const auto camera_name = key.substr(camera_prefix.size());
      std::lock_guard lock(cameras_mtx);
      auto it = cameras.find(camera_name);
      if (it != cameras.end()) {
        const auto& cam = it->second;
        coalsack::camera_t result;
        result.width = static_cast<int>(cam.width);
        result.height = static_cast<int>(cam.height);
        result.ppx = cam.intrin.cx;
        result.ppy = cam.intrin.cy;
        result.fx = cam.intrin.fx;
        result.fy = cam.intrin.fy;
        for (int i = 0; i < 5; ++i) result.coeffs[i] = cam.intrin.coeffs[i];
        const glm::mat4 inv = glm::inverse(cam.extrin.transform_matrix());
        for (int i = 0; i < 16; ++i) result.pose.data[i] = (&inv[0][0])[i];
        return result;
      }
    }
    return std::nullopt;
  }

  void set_cameras(const std::map<std::string, camera_t>& new_cameras) override {
    {
      std::lock_guard lock(cameras_mtx);
      cameras = new_cameras;
    }
    calibration_version.fetch_add(1);
  }

  void set_axis(const glm::mat4& new_axis) override {
    {
      std::lock_guard lock(axis_mtx);
      axis = new_axis;
    }
    calibration_version.fetch_add(1);
  }

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(cameras, axis);
  }

  stargazer::mvpose::mvpose_inference_result reconstruct(
      const std::map<std::string, camera_t>& cameras, const std::map<std::string, cv::Mat>& frame,
      const glm::mat4& axis, std::vector<std::string>& out_view_names) {
    using namespace stargazer::mvpose;

    if (!pose_estimator) {
      pose_estimator = std::make_unique<stargazer::mvpose::mvpose>(rtm_config, assoc_config);
    }

    std::vector<cv::Mat> images_list;
    std::vector<camera_t> cameras_list;

    if (frame.size() <= 1) {
      return {};
    }

    for (const auto& [camera_name, image] : frame) {
      if (cameras.find(camera_name) == cameras.end() || image.empty()) {
        continue;
      }
      out_view_names.push_back(camera_name);
      cameras_list.push_back(apply_scene_axis(cameras.at(camera_name), axis));
      images_list.push_back(image);
    }

    if (images_list.size() <= 1) {
      return {};
    }

    return pose_estimator->inference_with_matches(images_list, cameras_list);
  }

  virtual void process(std::string input_name, graph_message_ptr message) override {
    if (input_name == "cameras") {
      if (auto camera_msg = std::dynamic_pointer_cast<object_message>(message)) {
        {
          std::lock_guard lock(cameras_mtx);
          for (const auto& [name, field] : camera_msg->get_fields()) {
            if (auto cm = std::dynamic_pointer_cast<camera_message>(field)) {
              cameras[name] = cm->get_camera();
            }
          }
        }
        calibration_version.fetch_add(1);
      }
      return;
    }
    if (input_name == "axis") {
      if (auto obj_msg = std::dynamic_pointer_cast<object_message>(message)) {
        {
          std::lock_guard lock(axis_mtx);
          for (const auto& [id, field] : obj_msg->get_fields()) {
            if (auto scene_msg = std::dynamic_pointer_cast<scene_message>(field)) {
              axis = scene_msg->get_scene().axis;
            }
          }
        }
        calibration_version.fetch_add(1);
      }
      return;
    }

    static constexpr std::string_view single_camera_prefix = "camera.";
    if (input_name.rfind(single_camera_prefix.data(), 0) == 0) {
      const auto camera_name = input_name.substr(single_camera_prefix.size());
      if (auto obj_msg = std::dynamic_pointer_cast<object_message>(message)) {
        {
          std::lock_guard lock(cameras_mtx);
          for (const auto& [id, field] : obj_msg->get_fields()) {
            if (auto cam_msg = std::dynamic_pointer_cast<camera_message>(field)) {
              cameras[camera_name] = cam_msg->get_camera();
            }
          }
        }
        calibration_version.fetch_add(1);
      }
      return;
    }

    if (auto frame_msg = std::dynamic_pointer_cast<frame_message<object_message>>(message)) {
      const auto obj_msg = frame_msg->get_data();
      const double frame_ts_ms = frame_msg->get_timestamp();

      std::map<std::string, camera_t> current_cameras;
      glm::mat4 current_axis;
      {
        std::lock_guard lock(cameras_mtx);
        current_cameras = this->cameras;
      }
      {
        std::lock_guard lock(axis_mtx);
        current_axis = this->axis;
      }

      // Build deterministic camera index order matching sorted map keys.
      std::vector<std::string> all_camera_names;
      std::map<std::string, uint32_t> name_to_cam_idx;
      all_camera_names.reserve(current_cameras.size());
      for (const auto& [cam_name, _] : current_cameras) {
        name_to_cam_idx[cam_name] = static_cast<uint32_t>(all_camera_names.size());
        all_camera_names.push_back(cam_name);
      }

      std::map<std::string, cv::Mat> images;
      std::map<std::string, double> view_timestamps_ms;

      for (const auto& [name, field] : obj_msg.get_fields()) {
        if (current_cameras.find(name) == current_cameras.end()) {
          continue;
        }
        const coalsack::image* img_ptr = nullptr;
        double view_ts = frame_ts_ms;
        if (auto img_frame = std::dynamic_pointer_cast<frame_message<coalsack::image>>(field)) {
          img_ptr = &img_frame->get_data();
          if (img_frame->get_timestamp() != 0.0) {
            view_ts = img_frame->get_timestamp();
          }
        } else if (auto img_msg = std::dynamic_pointer_cast<image_message>(field)) {
          img_ptr = &img_msg->get_image();
        }
        if (!img_ptr || img_ptr->get_width() == 0 || img_ptr->get_height() == 0 ||
            img_ptr->get_data() == nullptr) {
          continue;
        }
        cv::Mat img(img_ptr->get_height(), img_ptr->get_width(),
                    convert_to_cv_type(img_ptr->get_format()),
                    const_cast<uint8_t*>(img_ptr->get_data()), img_ptr->get_stride());
        images[name] = img;
        view_timestamps_ms[name] = view_ts;
      }

      if (images.size() < 2) {
        return;
      }

      std::vector<std::string> active_view_names;
      const auto infer_result =
          reconstruct(current_cameras, images, current_axis, active_view_names);

      std::map<std::string, size_t> active_name_to_idx;
      for (size_t i = 0; i < active_view_names.size(); ++i) {
        active_name_to_idx[active_view_names[i]] = i;
      }

      reconstruction_result_t generic_result;
      generic_result.num_keypoints = infer_result.num_joints;
      generic_result.calibration_version = calibration_version.load();

      generic_result.points3d.reserve(infer_result.points3d.size());
      for (const auto& p : infer_result.points3d) {
        if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
          generic_result.points3d.push_back({p.x, p.y, p.z});
        }
      }

      // Emit one view_result_t per calibrated camera so camera_index matches CalibrationSnapshot.
      generic_result.views.reserve(all_camera_names.size());
      for (uint32_t cam_idx = 0; cam_idx < all_camera_names.size(); ++cam_idx) {
        const auto& cam_name = all_camera_names[cam_idx];
        view_result_t view;
        view.camera_index = cam_idx;
        view.name = cam_name;

        const auto active_it = active_name_to_idx.find(cam_name);
        if (active_it == active_name_to_idx.end() ||
            active_it->second >= infer_result.views.size()) {
          view.dropped = true;
          view.capture_timestamp_us = 0;
          view.sync_delta_ms = 0.0f;
          generic_result.views.push_back(std::move(view));
          continue;
        }

        const size_t active_idx = active_it->second;
        const double view_ts_ms = view_timestamps_ms[cam_name];
        view.dropped = false;
        view.capture_timestamp_us = static_cast<int64_t>(std::llround(view_ts_ms * 1000.0));
        view.sync_delta_ms = static_cast<float>(view_ts_ms - frame_ts_ms);

        const auto& mv_view = infer_result.views[active_idx];
        view.detections.reserve(mv_view.poses.size());
        for (const auto& mvpose_pose : mv_view.poses) {
          detection2d_t detection;
          detection.bbox.left = mvpose_pose.bbox.x;
          detection.bbox.top = mvpose_pose.bbox.y;
          detection.bbox.right = mvpose_pose.bbox.x + mvpose_pose.bbox.width;
          detection.bbox.bottom = mvpose_pose.bbox.y + mvpose_pose.bbox.height;
          detection.bbox_score = mvpose_pose.bbox_score;
          detection.undistorted = mvpose_pose.undistorted;
          detection.flip_tta_body = mvpose_pose.flip_tta_body;

          detection.keypoints.reserve(mvpose_pose.joints.size());
          for (const auto& joint : mvpose_pose.joints) {
            detection.keypoints.push_back({joint.x, joint.y});
          }
          detection.scores = mvpose_pose.scores;
          view.detections.push_back(std::move(detection));
        }
        generic_result.views.push_back(std::move(view));
      }

      // Map active-view indices back to canonical calibrated camera indices in matches and persons.
      generic_result.matches.reserve(infer_result.matched_list.size());
      for (const auto& m : infer_result.matched_list) {
        match_t remapped;
        remapped.reserve(m.size());
        for (const auto& [active_v, det_idx] : m) {
          if (active_v < active_view_names.size()) {
            remapped.emplace_back(name_to_cam_idx.at(active_view_names[active_v]), det_idx);
          }
        }
        generic_result.matches.push_back(std::move(remapped));
      }

      generic_result.persons.reserve(infer_result.persons.size());
      for (const auto& src_p : infer_result.persons) {
        person_primitive3d_t dst_p;
        dst_p.pelvis_center = {src_p.pelvis_center.x(), src_p.pelvis_center.y(),
                               src_p.pelvis_center.z()};
        dst_p.body_bias_applied = src_p.body_bias_applied;
        dst_p.weak_body_pairs.assign(src_p.weak_body_pairs.begin(), src_p.weak_body_pairs.end());

        dst_p.sources.reserve(src_p.sources.size());
        for (const auto& src_ref : src_p.sources) {
          if (src_ref.camera_index >= active_view_names.size()) {
            continue;
          }
          view_detection_ref_t ref;
          ref.camera_index = name_to_cam_idx.at(active_view_names[src_ref.camera_index]);
          ref.detection_index = src_ref.detection_index;
          ref.chain_consistent = src_ref.chain_consistent;
          ref.corrected_body_uvs.assign(src_ref.corrected_body_uvs.begin(),
                                        src_ref.corrected_body_uvs.end());
          dst_p.sources.push_back(std::move(ref));
        }

        dst_p.keypoints3d.reserve(src_p.keypoints_xyz.size());
        dst_p.keypoints_conf.reserve(src_p.keypoints_conf.size());
        dst_p.inlier_views.reserve(src_p.inlier_views.size());
        for (size_t k = 0; k < src_p.keypoints_xyz.size(); ++k) {
          const auto& pt = src_p.keypoints_xyz[k];
          if (src_p.keypoints_conf[k] > 0.0f && pt.allFinite()) {
            dst_p.keypoints3d.push_back({pt.x(), pt.y(), pt.z()});
            dst_p.keypoints_conf.push_back(src_p.keypoints_conf[k]);
            dst_p.inlier_views.push_back(src_p.inlier_views[k]);
          } else {
            dst_p.keypoints3d.push_back({0.0f, 0.0f, 0.0f});
            dst_p.keypoints_conf.push_back(0.0f);
            dst_p.inlier_views.push_back(0u);
          }
        }

        dst_p.left_hand = convert_hand(src_p.left_hand);
        dst_p.right_hand = convert_hand(src_p.right_hand);
        generic_result.persons.push_back(std::move(dst_p));
      }

      auto result_msg = std::make_shared<reconstruction_result_message>();
      result_msg->set_result(generic_result);
      result_msg->set_cameras(current_cameras);
      result_msg->set_axis(current_axis);
      result_msg->set_frame_number(frame_msg->get_frame_number());
      result_msg->set_timestamp(frame_ts_ms);

      output->send(result_msg);
    }
  }
};

}  // namespace stargazer

COALSACK_REGISTER_NODE(stargazer::mvpose_reconstruct_node, stargazer::image_reconstruct_node)
