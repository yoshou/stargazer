#include "hand_denoise_mlp.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace stargazer::mvpose {

namespace {

constexpr std::array<int, 5> kPalmScoreIndices = {0, 5, 9, 13, 17};

inline float silu_clamped(float x) {
  const float c = std::clamp(x, -40.0f, 40.0f);
  return x / (1.0f + std::exp(-c));
}

inline Eigen::Vector3d safe_unit(const Eigen::Vector3d& v) {
  const double n = v.norm();
  return (n > 1e-12) ? Eigen::Vector3d(v / n) : Eigen::Vector3d::Zero();
}

bool read_f32_vector(std::ifstream& ifs, std::vector<float>& dst, size_t count) {
  dst.resize(count);
  return static_cast<bool>(
      ifs.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(count * 4)));
}

}  // namespace

bool hand_denoise_mlp::load(const std::string& path) {
  loaded_ = false;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    spdlog::warn("hand_denoise_mlp: failed to open {}", path);
    return false;
  }

  char magic[4] = {};
  uint32_t header[5] = {};
  if (!ifs.read(magic, 4) || std::memcmp(magic, "SGHA", 4) != 0) {
    spdlog::error("hand_denoise_mlp: invalid magic in {}", path);
    return false;
  }
  if (!ifs.read(reinterpret_cast<char*>(header), sizeof(header))) {
    spdlog::error("hand_denoise_mlp: truncated header in {}", path);
    return false;
  }

  const uint32_t version = header[0];
  in_dim_ = header[1];
  h0_ = header[2];
  h1_ = header[3];
  out_dim_ = header[4];

  if (version != 1 || in_dim_ != kExpectedInDim || out_dim_ != kExpectedOutDim || h0_ == 0 ||
      h1_ == 0) {
    spdlog::error("hand_denoise_mlp: unsupported format v{} ({}->{}->{}->{}) in {}", version,
                  in_dim_, h0_, h1_, out_dim_, path);
    return false;
  }

  std::vector<float> buf_mu, buf_sd, buf_offset, buf_scale;
  std::vector<float> buf_w0, buf_b0, buf_w1, buf_b1, buf_w2, buf_b2;
  if (!read_f32_vector(ifs, buf_mu, in_dim_) || !read_f32_vector(ifs, buf_sd, in_dim_) ||
      !read_f32_vector(ifs, buf_offset, out_dim_) || !read_f32_vector(ifs, buf_scale, out_dim_) ||
      !read_f32_vector(ifs, buf_w0, in_dim_ * h0_) || !read_f32_vector(ifs, buf_b0, h0_) ||
      !read_f32_vector(ifs, buf_w1, h0_ * h1_) || !read_f32_vector(ifs, buf_b1, h1_) ||
      !read_f32_vector(ifs, buf_w2, h1_ * out_dim_) || !read_f32_vector(ifs, buf_b2, out_dim_)) {
    spdlog::error("hand_denoise_mlp: truncated weight payload in {}", path);
    return false;
  }

  mu_ = Eigen::Map<const Eigen::VectorXf>(buf_mu.data(), in_dim_);
  sd_ = Eigen::Map<const Eigen::VectorXf>(buf_sd.data(), in_dim_);
  offset_ = Eigen::Map<const Eigen::VectorXf>(buf_offset.data(), out_dim_);
  scale_ = Eigen::Map<const Eigen::VectorXf>(buf_scale.data(), out_dim_);

  w0_ = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      buf_w0.data(), in_dim_, h0_);
  b0_ = Eigen::Map<const Eigen::VectorXf>(buf_b0.data(), h0_);
  w1_ = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      buf_w1.data(), h0_, h1_);
  b1_ = Eigen::Map<const Eigen::VectorXf>(buf_b1.data(), h1_);
  w2_ = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
      buf_w2.data(), h1_, out_dim_);
  b2_ = Eigen::Map<const Eigen::VectorXf>(buf_b2.data(), out_dim_);

  loaded_ = true;
  spdlog::info("hand_denoise_mlp: loaded {} ({}->{}->{}->{})", path, in_dim_, h0_, h1_, out_dim_);
  return true;
}

Eigen::Matrix3d hand_denoise_mlp::palm_frame(
    const std::array<Eigen::Vector3d, kNumHandLandmarks>& x_mm, int side) {
  const Eigen::Vector3d base_mean = 0.25 * (x_mm[5] + x_mm[9] + x_mm[13] + x_mm[17]);
  const Eigen::Vector3d u = safe_unit(base_mean - x_mm[0]);
  const Eigen::Vector3d across = (x_mm[17] - x_mm[5]) + 0.4 * (x_mm[13] - x_mm[9]);
  const Eigen::Vector3d perp_across = across - across.dot(u) * u;
  const Eigen::Vector3d w = safe_unit(perp_across);
  const double sign = (side == 0) ? -1.0 : 1.0;
  const Eigen::Vector3d v = w.cross(u) * sign;

  Eigen::Matrix3d R;
  R.col(0) = u;
  R.col(1) = v;
  R.col(2) = w;
  return R;
}

hand_primitive_data_t hand_denoise_mlp::estimate(
    int side, const std::vector<camera_model_t>& cameras, const Eigen::Vector3d& body_wrist_m,
    const std::vector<triangulated_point_t>& raw_hand,
    const std::vector<std::vector<Eigen::Vector2d>>& uv_views,
    const std::vector<std::vector<double>>& score_views) const {
  hand_primitive_data_t out;
  if (raw_hand.size() < kNumHandLandmarks) {
    return out;
  }

  const Eigen::Vector3d wrist_mm =
      body_wrist_m.allFinite() ? Eigen::Vector3d(body_wrist_m * 1000.0) : Eigen::Vector3d::Zero();

  std::array<Eigen::Vector3d, kNumHandLandmarks> x_mm;
  bool any_observed = false;
  for (int k = 0; k < kNumHandLandmarks; ++k) {
    const bool present = raw_hand[k].valid && raw_hand[k].position.allFinite();
    out.raw_valid[k] = present;
    if (present) {
      x_mm[k] = raw_hand[k].position * 1000.0;
      any_observed = true;
    } else {
      x_mm[k] = wrist_mm;
    }
  }
  out.observed = any_observed;

  // Compute 2-view geometric + heatmap evidence matching hands.py:evidence().
  const size_t num_views = cameras.size();
  std::array<double, kNumHandLandmarks> pair_scores{};
  pair_scores.fill(0.0);
  std::array<double, kNumHandLandmarks> support{};
  support.fill(0.0);

  if (num_views >= 2 && uv_views.size() == num_views && score_views.size() == num_views) {
    std::vector<double> votes(num_views, 0.0);
    for (int k = 0; k < kNumHandLandmarks; ++k) {
      const Eigen::Vector3d pt_m = x_mm[k] * 0.001;
      for (size_t v = 0; v < num_views; ++v) {
        double vote = 0.0;
        if (k < static_cast<int>(uv_views[v].size()) &&
            k < static_cast<int>(score_views[v].size()) && uv_views[v][k].allFinite() &&
            std::isfinite(score_views[v][k]) && cameras[v].K(0, 0) > 0.0) {
          double depth_m = 0.0;
          const Eigen::Vector2d proj = cameras[v].project(pt_m, &depth_m);
          const double mm_per_px = (depth_m * 1000.0) / cameras[v].K(0, 0);
          const double gap_mm = (proj - uv_views[v][k]).norm() * mm_per_px;
          if (std::isfinite(gap_mm)) {
            vote = score_views[v][k] / std::sqrt(1.0 + (gap_mm / 37.0) * (gap_mm / 37.0));
          }
        }
        votes[v] = std::isfinite(vote) ? vote : 0.0;
      }
      std::sort(votes.begin(), votes.end());
      const double pair = votes[num_views - 2];
      pair_scores[k] = pair;
      if (out.raw_valid[k]) {
        support[k] = std::clamp((pair - 0.25) / 0.50, 0.0, 1.0);
      }
    }
  }

  std::array<double, kNumHandDigits> conf{};
  for (int d = 0; d < kNumHandDigits; ++d) {
    const int base = 1 + 4 * d;
    double sum = 0.0;
    double mn = support[base];
    for (int m = 0; m < 4; ++m) {
      const double s = support[base + m];
      sum += s;
      mn = std::min(mn, s);
    }
    conf[d] = std::min(0.25 * sum, 0.3 + 0.7 * mn);
  }

  // Fallback when MLP weights are not loaded: pass raw landmarks with plausibility-gated conf.
  std::array<Eigen::Vector3d, kNumHandLandmarks> pose_mm = x_mm;
  std::array<float, kNumHandFlexion> bend_deg{};
  bend_deg.fill(0.0f);

  if (loaded_) {
    const Eigen::Matrix3d R = palm_frame(x_mm, side);
    const Eigen::Vector3d center = 0.25 * (x_mm[5] + x_mm[9] + x_mm[13] + x_mm[17]);

    Eigen::VectorXf inp(kExpectedInDim);
    for (int k = 0; k < kNumHandLandmarks; ++k) {
      const Eigen::Vector3d local = R.transpose() * (x_mm[k] - center);
      inp(3 * k + 0) = static_cast<float>(local.x());
      inp(3 * k + 1) = static_cast<float>(local.y());
      inp(3 * k + 2) = static_cast<float>(local.z());
    }
    for (int k = 0; k < kNumHandLandmarks; ++k) {
      inp(63 + k) = static_cast<float>(pair_scores[k]);
    }

    Eigen::VectorXf y = ((inp - mu_).cwiseQuotient(sd_)).cwiseMax(-3.0f).cwiseMin(3.0f);
    Eigen::VectorXf h0_act = w0_.transpose() * y + b0_;
    for (Eigen::Index i = 0; i < h0_act.size(); ++i) {
      h0_act(i) = silu_clamped(h0_act(i));
    }
    Eigen::VectorXf h1_act = w1_.transpose() * h0_act + b1_;
    for (Eigen::Index i = 0; i < h1_act.size(); ++i) {
      h1_act(i) = silu_clamped(h1_act(i));
    }
    const Eigen::VectorXf raw_out = w2_.transpose() * h1_act + b2_;
    const Eigen::VectorXf targets = raw_out.cwiseProduct(scale_) + offset_;

    for (int k = 0; k < kNumHandLandmarks; ++k) {
      const Eigen::Vector3d local(targets(3 * k + 0), targets(3 * k + 1), targets(3 * k + 2));
      pose_mm[k] = R * local + center;
    }
    for (int i = 0; i < kNumHandFlexion; ++i) {
      bend_deg[i] = targets(63 + i);
    }
  }

  // Anatomical plausibility gates (hands.py:estimate()).
  const Eigen::Vector3d finger_mean = 0.25 * (x_mm[5] + x_mm[9] + x_mm[13] + x_mm[17]);
  const double length_mm = (finger_mean - x_mm[0]).norm();
  const double width_mm = (x_mm[17] - x_mm[5]).norm();
  const double wrist_dist_mm = (x_mm[0] - wrist_mm).norm();
  const bool plausible = (length_mm > 32.0) && (length_mm < 155.0) && (width_mm > 16.0) &&
                         (width_mm < 125.0) && (wrist_dist_mm < 105.0);

  double palm_mean = 0.0;
  for (const int idx : kPalmScoreIndices) {
    palm_mean += pair_scores[idx];
  }
  palm_mean *= 0.2;
  const double palm_score = std::clamp((palm_mean - 0.23) / 0.42, 0.0, 1.0);
  const double palm_gate = plausible ? palm_score : 0.0;

  for (int d = 0; d < kNumHandDigits; ++d) {
    conf[d] *= palm_gate;
  }

  // Blend well-supported raw observations back into MLP predictions (0.19 * conf).
  for (int d = 0; d < kNumHandDigits; ++d) {
    const double alpha = 0.19 * conf[d];
    const int base = 1 + 4 * d;
    for (int m = 0; m < 4; ++m) {
      const int k = base + m;
      pose_mm[k] += alpha * (x_mm[k] - pose_mm[k]);
    }
  }

  // Cap confidence of partially triangulated digits at 0.20 (marks them inferred).
  for (int d = 0; d < kNumHandDigits; ++d) {
    const int base = 1 + 4 * d;
    bool all_valid = true;
    for (int m = 0; m < 4; ++m) {
      if (!out.raw_valid[base + m]) {
        all_valid = false;
        break;
      }
    }
    if (!all_valid) {
      conf[d] = std::min(conf[d], 0.20);
    }
  }

  for (int k = 0; k < kNumHandLandmarks; ++k) {
    out.landmarks[k] = (pose_mm[k] * 0.001).cast<float>();
  }
  out.flexion_deg = bend_deg;
  for (int d = 0; d < kNumHandDigits; ++d) {
    out.digit_confidence[d] = static_cast<float>(conf[d]);
    out.digit_inferred[d] = (conf[d] <= 0.22);
  }
  return out;
}

}  // namespace stargazer::mvpose
