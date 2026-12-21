/// @file board_calibration_node.hpp
/// @brief Metric multi-camera calibration node using a moving asymmetric 2x9 circle grid.
/// @ingroup calibration_nodes
#pragma once

#include <spdlog/spdlog.h>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "board_calibration.hpp"
#include "coalsack/core/graph_proc.h"
#include "coalsack/core/graph_proc_registry.h"
#include "messages.hpp"
#include "parameters.hpp"

namespace stargazer {

using namespace coalsack;

/// @brief Calibrates multi-camera intrinsics and extrinsics from a stationary floor board and a
///        moving 2x9 circle grid.
/// @details Collects 18-point asymmetric circle grid observations on @b "axis.<camera>" (floor
///          reference board) and @b "board.<camera>" (moving board track). On receipt of a
///          @b "calibrate" trigger, runs IPPE initialization + Schur-complement bundle adjustment
///          and emits calibrated Y-up metre `camera_message` entries plus an identity `scene_t`
///          on @b "default".
///
/// @par Inputs
/// - @b "calibrate"     — control signal (`graph_message`) — triggers bundle adjustment
/// - @b "axis.<cam>"    — `float2_list_message` — stationary floor 2x9 circle grid points
/// - @b "board.<cam>"   — `float2_list_message` — moving 2x9 circle grid track with timestamps
/// - @b "camera.<cam>"  — `object_message` — optional prior focal length / camera intrinsics
///
/// @par Outputs
/// - @b "default" — `object_message` — calibrated `camera_message` entries and identity `scene`
///
/// @par Properties
/// - `width`         (`int`, default `960`) — camera image width in pixels
/// - `height`        (`int`, default `540`) — camera image height in pixels
/// - `half_pitch_mm` (`double`, default `18.25`) — asymmetric circle grid half-pitch in mm
///
/// @see extrinsic_calibration_node, scene_calibration_node, dust3r_calibration_node
class board_calibration_node : public graph_node {
  graph_edge_ptr output_;
  calibration::board_calibration_config_t config_;

  mutable std::mutex mtx_;
  std::map<std::string, std::vector<std::array<Eigen::Vector2d, calibration::kBoardPoints>>>
      axis_samples_;
  std::map<std::string, calibration::board_observation_track_t> moving_tracks_;
  std::map<std::string, camera_t> prior_cameras_;

 public:
  board_calibration_node() : graph_node(), output_(std::make_shared<graph_edge>(this)) {
    set_output(output_);
  }

  void set_width(int w) { config_.image_width = w; }
  void set_height(int h) { config_.image_height = h; }
  void set_half_pitch_mm(double v) { config_.half_pitch_mm = v; }

  std::string get_proc_name() const override { return "board_calibration"; }

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(config_.image_width, config_.image_height, config_.half_pitch_mm);
  }

  void process(std::string input_name, graph_message_ptr message) override {
    if (input_name == "calibrate") {
      std::vector<std::string> names;
      std::vector<double> focals;
      std::vector<std::array<Eigen::Vector2d, calibration::kBoardPoints>> axis_medians;
      std::vector<calibration::board_observation_track_t> tracks;

      {
        std::lock_guard<std::mutex> lock(mtx_);
        for (const auto& [cam_name, samples] : axis_samples_) {
          if (samples.empty() || moving_tracks_.find(cam_name) == moving_tracks_.end()) {
            continue;
          }
          names.push_back(cam_name);
          double f = 0.45 * static_cast<double>(config_.image_width);
          if (auto it = prior_cameras_.find(cam_name);
              it != prior_cameras_.end() && it->second.intrin.fx > 0.0f) {
            f = static_cast<double>(it->second.intrin.fx);
          }
          focals.push_back(f);

          std::array<Eigen::Vector2d, calibration::kBoardPoints> med;
          std::vector<double> xs(samples.size()), ys(samples.size());
          for (int k = 0; k < calibration::kBoardPoints; ++k) {
            for (size_t s = 0; s < samples.size(); ++s) {
              xs[s] = samples[s][k].x();
              ys[s] = samples[s][k].y();
            }
            std::sort(xs.begin(), xs.end());
            std::sort(ys.begin(), ys.end());
            med[k] = Eigen::Vector2d(xs[xs.size() / 2], ys[ys.size() / 2]);
          }
          axis_medians.push_back(med);
          tracks.push_back(moving_tracks_.at(cam_name));
        }
      }

      if (names.size() < 2) {
        spdlog::warn("board_calibration: need at least 2 cameras with axis and board observations");
        return;
      }

      const auto res = calibration::calibrate_cameras_from_board(names, focals, axis_medians,
                                                                 tracks, {}, config_);
      if (!res.converged) {
        spdlog::error("board_calibration: calibration failed to converge");
        return;
      }

      auto obj_msg = std::make_shared<object_message>();
      for (const auto& cr : res.cameras) {
        spdlog::info("board_calibration: {} f={:.2f} held_out_med={:.3f}px", cr.name,
                     cr.camera.intrin.fx, cr.held_out_median_px);
        obj_msg->add_field(cr.name, std::make_shared<camera_message>(cr.camera));
      }
      scene_t scene;
      scene.axis = glm::mat4(1.0f);
      obj_msg->add_field("scene", std::make_shared<scene_message>(scene));
      output_->send(obj_msg);
      return;
    }

    static constexpr std::string_view kCameraPrefix = "camera.";
    if (input_name.rfind(kCameraPrefix.data(), 0) == 0) {
      const auto cam_name = input_name.substr(kCameraPrefix.size());
      if (auto obj_msg = std::dynamic_pointer_cast<object_message>(message)) {
        std::lock_guard<std::mutex> lock(mtx_);
        for (const auto& [_, field] : obj_msg->get_fields()) {
          if (auto cam_msg = std::dynamic_pointer_cast<camera_message>(field)) {
            prior_cameras_[cam_name] = cam_msg->get_camera();
          }
        }
      }
      return;
    }

    static constexpr std::string_view kAxisPrefix = "axis.";
    if (input_name.rfind(kAxisPrefix.data(), 0) == 0) {
      const auto cam_name = input_name.substr(kAxisPrefix.size());
      if (auto pts_msg = std::dynamic_pointer_cast<float2_list_message>(message)) {
        const auto& data = pts_msg->get_data();
        if (data.size() == calibration::kBoardPoints) {
          std::array<Eigen::Vector2d, calibration::kBoardPoints> obs;
          for (int k = 0; k < calibration::kBoardPoints; ++k) {
            obs[k] = Eigen::Vector2d(data[k].x, data[k].y);
          }
          std::lock_guard<std::mutex> lock(mtx_);
          axis_samples_[cam_name].push_back(obs);
        }
      }
      return;
    }

    static constexpr std::string_view kBoardPrefix = "board.";
    if (input_name.rfind(kBoardPrefix.data(), 0) == 0) {
      const auto cam_name = input_name.substr(kBoardPrefix.size());
      if (auto pts_msg = std::dynamic_pointer_cast<float2_list_message>(message)) {
        const auto& data = pts_msg->get_data();
        if (data.size() == calibration::kBoardPoints) {
          std::array<Eigen::Vector2d, calibration::kBoardPoints> obs;
          for (int k = 0; k < calibration::kBoardPoints; ++k) {
            obs[k] = Eigen::Vector2d(data[k].x, data[k].y);
          }
          std::lock_guard<std::mutex> lock(mtx_);
          auto& tr = moving_tracks_[cam_name];
          tr.timestamps_ms.push_back(pts_msg->get_timestamp());
          tr.points.push_back(obs);
        }
      }
    }
  }
};

}  // namespace stargazer

COALSACK_REGISTER_NODE(stargazer::board_calibration_node, coalsack::graph_node)
