#include "mvpose.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <opencv2/calib3d.hpp>

#include "associator.hpp"
#include "robust_triangulation.hpp"

namespace stargazer::mvpose {

namespace {

std::string resolve_weight_path(const std::string& configured, const std::string& filename) {
  namespace fs = std::filesystem;
  std::vector<fs::path> candidates = {
      fs::path(configured),
      fs::path("models/mvpose") / filename,
      fs::path("../models/mvpose") / filename,
      fs::path("../../models/mvpose") / filename,
  };
  for (const auto& p : candidates) {
    if (!p.empty() && fs::exists(p)) {
      return p.string();
    }
  }
  return configured;
}

// Undistort the 8 perimeter points (4 corners + 4 edge midpoints) of a distorted bbox so that
// undistorted crop ROIs remain accurately centered under wide-angle barrel distortion.
det_box_t undistort_bbox(const det_box_t& box, const camera_model_t& cam) {
  const auto& d = cam.dist_coeffs;
  const bool has_dist =
      (d[0] != 0.0f || d[1] != 0.0f || d[2] != 0.0f || d[3] != 0.0f || d[4] != 0.0f);
  if (!has_dist || cam.K(0, 0) <= 0.0 || cam.K(1, 1) <= 0.0) {
    return box;
  }

  const float mx = 0.5f * (box.left + box.right);
  const float my = 0.5f * (box.top + box.bottom);
  std::vector<cv::Point2f> pts = {
      {box.left, box.top},     {mx, box.top},    {box.right, box.top},   {box.right, my},
      {box.right, box.bottom}, {mx, box.bottom}, {box.left, box.bottom}, {box.left, my},
  };

  cv::Mat K = cv::Mat::eye(3, 3, CV_64F);
  K.at<double>(0, 0) = cam.K(0, 0);
  K.at<double>(1, 1) = cam.K(1, 1);
  K.at<double>(0, 2) = cam.K(0, 2);
  K.at<double>(1, 2) = cam.K(1, 2);
  cv::Mat dist = (cv::Mat_<double>(5, 1) << d[0], d[1], d[2], d[3], d[4]);

  std::vector<cv::Point2f> undist;
  cv::undistortPoints(pts, undist, K, dist, cv::noArray(), K);

  det_box_t out = box;
  out.left = undist[0].x;
  out.right = undist[0].x;
  out.top = undist[0].y;
  out.bottom = undist[0].y;
  for (const auto& p : undist) {
    out.left = std::min(out.left, p.x);
    out.right = std::max(out.right, p.x);
    out.top = std::min(out.top, p.y);
    out.bottom = std::max(out.bottom, p.y);
  }
  return out;
}

}  // namespace

mvpose::mvpose() : mvpose(rtm_config_t{}, association_config_t{}) {}

mvpose::mvpose(const rtm_config_t& config, const association_config_t& assoc_config)
    : config_(config), assoc_config_(assoc_config) {
  body_bias_.load(resolve_weight_path(config_.body_offsets_path, "body_offsets_mlp.bin"));
  hand_denoise_.load(resolve_weight_path(config_.hand_denoise_path, "hand_denoise_mlp.bin"));
}

mvpose::~mvpose() = default;

void mvpose::ensure_initialized() {
  if (!initialized_) {
    backend_ = create_rtm_inference_backend(config_);
    if (assoc_config_.enable_appearance_association) {
      const auto model = std::filesystem::path(config_.model_dir) / "associator.onnx";
      if (std::filesystem::is_regular_file(model)) {
        associator_ = std::make_unique<associator>(
            config_.model_dir, config_.gpu_devices.empty() ? 0 : config_.gpu_devices.front());
      } else {
        spdlog::warn("MVPose: {} missing, using geometry for association", model.string());
      }
    }
    initialized_ = true;
  }
}

std::vector<glm::vec3> mvpose::inference(const std::vector<cv::Mat>& images_list,
                                         const std::vector<stargazer::camera_t>& cameras_list) {
  return inference_with_matches(images_list, cameras_list).points3d;
}

mvpose_inference_result mvpose::inference_with_matches(
    const std::vector<cv::Mat>& images_list, const std::vector<stargazer::camera_t>& cameras_list) {
  mvpose_inference_result result;
  result.num_joints = kNumActiveKeypoints;

  const size_t num_views = images_list.size();
  if (num_views == 0 || cameras_list.size() != num_views) {
    return result;
  }

  ensure_initialized();

  std::vector<camera_model_t> cam_models(num_views);
  for (size_t v = 0; v < num_views; ++v) {
    camera_t cam = cameras_list[v];
    if (cam.width == 0 && !images_list[v].empty()) {
      cam.width = static_cast<uint32_t>(images_list[v].cols);
    }
    if (cam.height == 0 && !images_list[v].empty()) {
      cam.height = static_cast<uint32_t>(images_list[v].rows);
    }
    cam_models[v] = camera_model_t::from_camera_t(cam);
  }

  // Stage 1: Per-view RTMDet-M detection on raw BGR frames.
  const auto raw_boxes = backend_->detect(images_list);

  // Stage 2: Build undistorted crop requests for every detected person across all views.
  std::vector<pose_crop_request_t> crop_requests;
  std::vector<std::pair<size_t, size_t>> request_meta;
  std::vector<std::vector<det_box_t>> undist_boxes(num_views);

  for (size_t v = 0; v < num_views; ++v) {
    undist_boxes[v].reserve(raw_boxes[v].size());
    for (size_t d = 0; d < raw_boxes[v].size(); ++d) {
      const det_box_t ubox = config_.undistort_crops
                                 ? undistort_bbox(raw_boxes[v][d], cam_models[v])
                                 : raw_boxes[v][d];
      undist_boxes[v].push_back(ubox);

      pose_crop_request_t req;
      req.view_index = v;
      compute_pose_roi(ubox.left, ubox.top, ubox.right, ubox.bottom, req.roi_cx, req.roi_cy,
                       req.roi_scale);
      crop_requests.push_back(req);
      request_meta.emplace_back(v, d);
    }
  }

  // Stage 3: Batched RTMPose-L inference with dual-GPU Flip TTA.
  const auto pose_preds = backend_->predict_poses(images_list, cam_models, crop_requests);

  std::vector<std::vector<view_pose2d_t>> view_detections(num_views);
  for (size_t v = 0; v < num_views; ++v) {
    view_detections[v].resize(raw_boxes[v].size());
  }
  for (size_t r = 0; r < pose_preds.size(); ++r) {
    const auto [v, d] = request_meta[r];
    auto& det = view_detections[v][d];
    for (int j = 0; j < kNumCocoWholeBody; ++j) {
      det.keypoints[j] =
          Eigen::Vector2d(pose_preds[r].keypoints[j].x, pose_preds[r].keypoints[j].y);
      det.scores[j] = static_cast<double>(pose_preds[r].scores[j]);
    }
  }

  // The encoder uses RTMDet boxes in the original BGR frames, before pose ROI expansion.
  appearance_query appearance;
  if (associator_) {
    appearance = [&]() -> Eigen::MatrixXf {
      std::vector<cv::Mat> crops;
      for (size_t v = 0; v < num_views; ++v) {
        const auto& image = images_list[v];
        for (const auto& b : raw_boxes[v]) {
          if (!std::isfinite(b.left) || !std::isfinite(b.top) || !std::isfinite(b.right) ||
              !std::isfinite(b.bottom))
            return {};
          const int x0 = std::clamp(b.left, 0.f, float(image.cols));
          const int y0 = std::clamp(b.top, 0.f, float(image.rows));
          const int x1 = std::clamp(b.right, 0.f, float(image.cols));
          const int y1 = std::clamp(b.bottom, 0.f, float(image.rows));
          if (x1 <= x0 || y1 <= y0) return {};
          crops.push_back(image(cv::Rect(x0, y0, x1 - x0, y1 - y0)));
        }
      }
      return associator_->affinity(crops);
    };
  }
  result = reconstruct_from_detections(cam_models, view_detections, undist_boxes, appearance);
  for (size_t r = 0; r < pose_preds.size(); ++r) {
    const auto [v, d] = request_meta[r];
    if (v < result.views.size() && d < result.views[v].poses.size()) {
      result.views[v].poses[d].undistorted = pose_preds[r].undistorted;
      result.views[v].poses[d].flip_tta_body = pose_preds[r].flip_tta_body;
    }
  }
  return result;
}

mvpose_inference_result mvpose::reconstruct_from_detections(
    const std::vector<camera_model_t>& cameras,
    const std::vector<std::vector<view_pose2d_t>>& view_detections,
    const std::vector<std::vector<det_box_t>>& view_boxes, const appearance_query& appearance) {
  mvpose_inference_result result;
  result.num_joints = kNumActiveKeypoints;

  const size_t num_views = cameras.size();
  if (num_views == 0 || view_detections.size() != num_views) {
    return result;
  }

  // Populate per-view 2D active-65 detections (all detected people, unlinked).
  result.views.resize(num_views);
  for (size_t v = 0; v < num_views; ++v) {
    result.views[v].poses.reserve(view_detections[v].size());
    for (size_t d = 0; d < view_detections[v].size(); ++d) {
      mvpose_pose2d pose2d;
      if (v < view_boxes.size() && d < view_boxes[v].size()) {
        const auto& b = view_boxes[v][d];
        pose2d.bbox = cv::Rect2f(b.left, b.top, b.right - b.left, b.bottom - b.top);
        pose2d.bbox_score = b.score;
      }
      pose2d.joints.resize(kNumActiveKeypoints);
      pose2d.scores.resize(kNumActiveKeypoints);
      for (int a = 0; a < kNumActiveKeypoints; ++a) {
        const int wb = kActiveKeypointIndices[a];
        pose2d.joints[a] = cv::Point2f(static_cast<float>(view_detections[v][d].keypoints[wb].x()),
                                       static_cast<float>(view_detections[v][d].keypoints[wb].y()));
        pose2d.scores[a] = static_cast<float>(view_detections[v][d].scores[wb]);
      }
      pose2d.undistorted = config_.undistort_crops;
      pose2d.flip_tta_body = config_.flip_tta;
      result.views[v].poses.push_back(std::move(pose2d));
    }
  }

  if (num_views < 2) {
    return result;
  }

  // Stage 4: Stateless single-frame multi-view association (pelvis-ray voting + Hungarian).
  const auto associated =
      associate_single_frame(cameras, view_detections, assoc_config_, appearance);
  const double nan_val = std::numeric_limits<double>::quiet_NaN();

  for (const auto& assoc : associated) {
    person_primitive_data_t person;
    person.pelvis_center = assoc.pelvis_center.cast<float>();

    mvpose_match_t match;

    // Gather per-view 12 body and 53 extra observations for this candidate person.
    std::vector<std::vector<Eigen::Vector2d>> body_uv(
        num_views,
        std::vector<Eigen::Vector2d>(kNumBodyJoints, Eigen::Vector2d::Constant(nan_val)));
    std::vector<std::vector<double>> body_scores(num_views,
                                                 std::vector<double>(kNumBodyJoints, 0.0));
    std::vector<std::vector<Eigen::Vector2d>> extra_uv(
        num_views,
        std::vector<Eigen::Vector2d>(kNumExtraJoints, Eigen::Vector2d::Constant(nan_val)));
    std::vector<std::vector<double>> extra_scores(num_views,
                                                  std::vector<double>(kNumExtraJoints, 0.0));

    for (size_t v = 0; v < num_views; ++v) {
      const int det_id = assoc.view_detection_ids[v];
      if (det_id < 0 || static_cast<size_t>(det_id) >= view_detections[v].size()) {
        continue;
      }
      match.emplace_back(v, static_cast<size_t>(det_id));
      const auto& det = view_detections[v][det_id];
      for (int j = 0; j < kNumBodyJoints; ++j) {
        const int wb = kBodyRtmIndices[j];
        body_uv[v][j] = det.keypoints[wb];
        body_scores[v][j] = det.scores[wb];
      }
      for (int j = 0; j < kNumExtraJoints; ++j) {
        const int wb = kExtraIndices[j];
        extra_uv[v][j] = det.keypoints[wb];
        extra_scores[v][j] = det.scores[wb];
      }
    }

    if (match.size() < 2) {
      continue;
    }

    // Stage 5: Initial body triangulation + 100 mm chain-consistency gate (bias.py:observations).
    std::vector<triangulated_point_t> initial_raw;
    std::vector<std::vector<double>> filtered_body_scores;
    std::vector<bool> consistent_views;
    check_chain_consistency(cameras, body_uv, body_scores, initial_raw, filtered_body_scores,
                            consistent_views, assoc_config_.chain_gate_m);

    // Stage 6: Single-frame opposite-limb extrapolation + body 2D bias MLP + self-occlusion +
    // weak-stereo rescue weights.
    std::array<Eigen::Vector3d, kNumBodyJoints> approx_body;
    const bool has_approx =
        body_bias_mlp::extrapolate_missing_body_joints(initial_raw, approx_body);

    std::vector<std::vector<Eigen::Vector2d>> corrected_body_uv = body_uv;
    if (has_approx && body_bias_.is_loaded()) {
      corrected_body_uv = body_bias_.correct(cameras, approx_body, body_uv, filtered_body_scores);
      person.body_bias_applied = true;
    }

    if (has_approx) {
      body_bias_mlp::apply_occlusion_and_relative_weights(
          cameras, approx_body, filtered_body_scores, person.weak_body_pairs);
    }

    // Store per-view references and corrected 12 body joints for Marionette 16F 2D BA.
    for (size_t v = 0; v < num_views; ++v) {
      const int det_id = assoc.view_detection_ids[v];
      if (det_id < 0) {
        continue;
      }
      view_detection_ref_data_t ref;
      ref.camera_index = static_cast<uint32_t>(v);
      ref.detection_index = static_cast<uint32_t>(det_id);
      ref.chain_consistent = consistent_views[v];
      for (int j = 0; j < kNumBodyJoints; ++j) {
        ref.corrected_body_uvs[3 * j + 0] = static_cast<float>(corrected_body_uv[v][j].x());
        ref.corrected_body_uvs[3 * j + 1] = static_cast<float>(corrected_body_uv[v][j].y());
        ref.corrected_body_uvs[3 * j + 2] = static_cast<float>(filtered_body_scores[v][j]);
      }
      person.sources.push_back(std::move(ref));
    }

    // Stage 7: Final single-frame triangulation of all 65 active keypoints (12 body + 53 extra).
    const auto final_body = triangulate_joints(cameras, corrected_body_uv, filtered_body_scores);
    auto final_extra = triangulate_joints(cameras, extra_uv, extra_scores);

    // Anatomical radius gates for face (0.43 m), feet (0.32 m), and hands (0.265 m).
    if (has_approx) {
      const Eigen::Vector3d neck_ref = 0.5 * (approx_body[0] + approx_body[6]);
      const std::array<std::tuple<Eigen::Vector3d, int, int, double>, 5> gates = {{
          {neck_ref, 0, 5, 0.43},
          {approx_body[5], 5, 8, 0.32},
          {approx_body[11], 8, 11, 0.32},
          {approx_body[2], 11, 32, 0.265},
          {approx_body[8], 32, 53, 0.265},
      }};
      for (const auto& [origin, start, stop, radius] : gates) {
        for (int idx = start; idx < stop; ++idx) {
          if (final_extra[idx].valid && (final_extra[idx].position - origin).norm() > radius) {
            final_extra[idx].valid = false;
            final_extra[idx].confidence = 0.0f;
            final_extra[idx].inlier_views = 0;
            final_extra[idx].position = Eigen::Vector3d::Constant(nan_val);
          }
        }
      }
    }

    // Populate active-65 keypoint arrays and legacy flat points3d list.
    for (int j = 0; j < kNumBodyJoints; ++j) {
      const int active_idx = wholebody_to_active65(kBodyRtmIndices[j]);
      if (active_idx >= 0 && final_body[j].valid) {
        person.keypoints_xyz[active_idx] = final_body[j].position.cast<float>();
        person.keypoints_conf[active_idx] = final_body[j].confidence;
        person.inlier_views[active_idx] = final_body[j].inlier_views;
      }
    }
    for (int j = 0; j < kNumExtraJoints; ++j) {
      const int active_idx = wholebody_to_active65(kExtraIndices[j]);
      if (active_idx >= 0 && final_extra[j].valid) {
        person.keypoints_xyz[active_idx] = final_extra[j].position.cast<float>();
        person.keypoints_conf[active_idx] = final_extra[j].confidence;
        person.inlier_views[active_idx] = final_extra[j].inlier_views;
      }
    }

    // Stage 8: Stateless 3D hand denoising & PIP/DIP flexion MLP (hands.npz).
    for (int side = 0; side < 2; ++side) {
      const int extra_offset = (side == 0) ? 11 : 32;
      const int wrist_body_idx = (side == 0) ? 2 : 8;
      Eigen::Vector3d wrist_ref = Eigen::Vector3d::Constant(nan_val);
      if (final_body[wrist_body_idx].valid) {
        wrist_ref = final_body[wrist_body_idx].position;
      } else if (has_approx) {
        wrist_ref = approx_body[wrist_body_idx];
      }

      std::vector<triangulated_point_t> raw_hand(
          final_extra.begin() + extra_offset,
          final_extra.begin() + extra_offset + kNumHandLandmarks);
      std::vector<std::vector<Eigen::Vector2d>> hand_uv(num_views);
      std::vector<std::vector<double>> hand_scores(num_views);
      for (size_t v = 0; v < num_views; ++v) {
        hand_uv[v].assign(extra_uv[v].begin() + extra_offset,
                          extra_uv[v].begin() + extra_offset + kNumHandLandmarks);
        hand_scores[v].assign(extra_scores[v].begin() + extra_offset,
                              extra_scores[v].begin() + extra_offset + kNumHandLandmarks);
      }

      auto hand_prim =
          hand_denoise_.estimate(side, cameras, wrist_ref, raw_hand, hand_uv, hand_scores);
      if (side == 0) {
        person.left_hand = std::move(hand_prim);
      } else {
        person.right_hand = std::move(hand_prim);
      }
    }

    // Legacy points3d output (valid active keypoints for viewer marker compatibility).
    for (int a = 0; a < kNumActiveKeypoints; ++a) {
      if (person.keypoints_conf[a] > 0.0f && person.keypoints_xyz[a].allFinite()) {
        const auto& pt = person.keypoints_xyz[a];
        result.points3d.emplace_back(pt.x(), pt.y(), pt.z());
      }
    }

    result.matched_list.push_back(std::move(match));
    result.persons.push_back(std::move(person));
  }

  return result;
}

}  // namespace stargazer::mvpose
