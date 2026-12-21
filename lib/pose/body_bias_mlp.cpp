#include "body_bias_mlp.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

namespace stargazer::mvpose {

namespace {

constexpr std::array<int, kNumBodyJoints> kPrevJoint = {3, 0, 1, 0, 3, 4, 9, 6, 7, 6, 9, 10};
constexpr std::array<int, kNumBodyJoints> kNextJoint = {1, 2, 0, 4, 5, 3, 7, 8, 6, 10, 11, 9};
constexpr std::array<std::pair<int, int>, 6> kSkeletonPairs = {
    {{0, 6}, {3, 9}, {0, 3}, {3, 4}, {4, 5}, {0, 1}}};
constexpr std::array<int, kNumBodyJoints> kFillOrder = {0, 6, 3, 9, 1, 7, 4, 10, 2, 8, 5, 11};

inline float silu_clamped(float x) {
  const float c = std::clamp(x, -40.0f, 40.0f);
  return x / (1.0f + std::exp(-c));
}

bool read_f32_vector(std::ifstream& ifs, std::vector<float>& dst, size_t count) {
  dst.resize(count);
  return static_cast<bool>(
      ifs.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(count * 4)));
}

}  // namespace

bool body_bias_mlp::load(const std::string& path) {
  loaded_ = false;
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    spdlog::warn("body_bias_mlp: failed to open {}", path);
    return false;
  }

  char magic[4] = {};
  uint32_t header[6] = {};
  if (!ifs.read(magic, 4) || std::memcmp(magic, "SGBO", 4) != 0) {
    spdlog::error("body_bias_mlp: invalid magic in {}", path);
    return false;
  }
  if (!ifs.read(reinterpret_cast<char*>(header), sizeof(header))) {
    spdlog::error("body_bias_mlp: truncated header in {}", path);
    return false;
  }

  const uint32_t version = header[0];
  const uint32_t num_joints = header[1];
  feat_dim_ = header[2];
  h0_ = header[3];
  h1_ = header[4];
  out_dim_ = header[5];

  if (version != 1 || num_joints != kExpectedJoints || feat_dim_ != kExpectedFeatDim ||
      out_dim_ != kExpectedOutDim || h0_ == 0 || h1_ == 0) {
    spdlog::error("body_bias_mlp: unsupported format v{} ({}x{}->{}->{}->{}) in {}", version,
                  num_joints, feat_dim_, h0_, h1_, out_dim_, path);
    return false;
  }

  std::vector<float> buf_mean, buf_sd, buf_w0, buf_b0, buf_w1, buf_b1, buf_w2, buf_b2;
  if (!read_f32_vector(ifs, buf_mean, num_joints * feat_dim_) ||
      !read_f32_vector(ifs, buf_sd, num_joints * feat_dim_) ||
      !read_f32_vector(ifs, buf_w0, num_joints * feat_dim_ * h0_) ||
      !read_f32_vector(ifs, buf_b0, num_joints * h0_) ||
      !read_f32_vector(ifs, buf_w1, num_joints * h0_ * h1_) ||
      !read_f32_vector(ifs, buf_b1, num_joints * h1_) ||
      !read_f32_vector(ifs, buf_w2, num_joints * h1_ * out_dim_) ||
      !read_f32_vector(ifs, buf_b2, num_joints * out_dim_)) {
    spdlog::error("body_bias_mlp: truncated weight payload in {}", path);
    return false;
  }

  for (uint32_t j = 0; j < num_joints; ++j) {
    auto& w = joints_[j];
    w.mean = Eigen::Map<const Eigen::VectorXf>(buf_mean.data() + j * feat_dim_, feat_dim_);
    w.sd = Eigen::Map<const Eigen::VectorXf>(buf_sd.data() + j * feat_dim_, feat_dim_);

    // Binary weights are stored in C row-major order: [in_dim, out_dim].
    w.w0 = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
        buf_w0.data() + j * feat_dim_ * h0_, feat_dim_, h0_);
    w.b0 = Eigen::Map<const Eigen::VectorXf>(buf_b0.data() + j * h0_, h0_);

    w.w1 = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
        buf_w1.data() + j * h0_ * h1_, h0_, h1_);
    w.b1 = Eigen::Map<const Eigen::VectorXf>(buf_b1.data() + j * h1_, h1_);

    w.w2 = Eigen::Map<const Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
        buf_w2.data() + j * h1_ * out_dim_, h1_, out_dim_);
    w.b2 = Eigen::Map<const Eigen::VectorXf>(buf_b2.data() + j * out_dim_, out_dim_);
  }

  loaded_ = true;
  spdlog::info("body_bias_mlp: loaded {} ({} joints, {}->{}->{}->{})", path, num_joints, feat_dim_,
               h0_, h1_, out_dim_);
  return true;
}

bool body_bias_mlp::extrapolate_missing_body_joints(
    const std::vector<triangulated_point_t>& raw_body,
    std::array<Eigen::Vector3d, kNumBodyJoints>& out) {
  if (raw_body.size() < kNumBodyJoints) {
    return false;
  }
  const double nan_val = std::numeric_limits<double>::quiet_NaN();
  for (int j = 0; j < kNumBodyJoints; ++j) {
    if (raw_body[j].valid && raw_body[j].position.allFinite()) {
      out[j] = raw_body[j].position;
    } else {
      out[j] = Eigen::Vector3d::Constant(nan_val);
    }
  }

  for (const int j : kFillOrder) {
    if (out[j].allFinite()) {
      continue;
    }
    const int opposite = (j + 6) % 12;
    if (j % 3 == 0) {
      const int near = (j % 6 == 0) ? (j + 3) : (j - 3);
      const int near_opp = (near + 6) % 12;
      if (out[opposite].allFinite() && out[near].allFinite() && out[near_opp].allFinite()) {
        out[j] = out[opposite] + out[near] - out[near_opp];
      }
    } else if (out[j - 1].allFinite()) {
      Eigen::Vector3d diff;
      if (out[opposite].allFinite() && out[opposite - 1].allFinite()) {
        diff = out[opposite] - out[opposite - 1];
      } else {
        // Right-handed Y-up metres: downward along an arm (-0.28 m) or leg (-0.39 m).
        diff = Eigen::Vector3d(0.0, (j % 6 < 3) ? -0.28 : -0.39, 0.0);
      }
      out[j] = out[j - 1] + diff;
    }
  }

  for (int j = 0; j < kNumBodyJoints; ++j) {
    if (!out[j].allFinite()) {
      return false;
    }
  }
  return true;
}

std::vector<std::vector<Eigen::Vector2d>> body_bias_mlp::correct(
    const std::vector<camera_model_t>& cameras,
    const std::array<Eigen::Vector3d, kNumBodyJoints>& pose_m,
    const std::vector<std::vector<Eigen::Vector2d>>& uv_views,
    const std::vector<std::vector<double>>& score_views) const {
  if (!loaded_ || cameras.size() != uv_views.size() || cameras.size() != score_views.size()) {
    return uv_views;
  }

  const size_t num_views = cameras.size();
  std::vector<std::vector<Eigen::Vector2d>> corrected = uv_views;

  Eigen::VectorXf feat(kExpectedFeatDim);
  Eigen::VectorXf h0_act(h0_);
  Eigen::VectorXf h1_act(h1_);

  for (size_t v = 0; v < num_views; ++v) {
    if (uv_views[v].size() < kNumBodyJoints || score_views[v].size() < kNumBodyJoints) {
      continue;
    }
    const auto& cam = cameras[v];
    const double fx = cam.K(0, 0);
    const double fy = cam.K(1, 1);
    if (fx <= 0.0 || fy <= 0.0) {
      continue;
    }

    // Camera-frame 3D joint positions in millimetres (matches bias.py).
    std::array<Eigen::Vector3d, kNumBodyJoints> p_mm;
    for (int j = 0; j < kNumBodyJoints; ++j) {
      p_mm[j] = (cam.R * pose_m[j] + cam.t) * 1000.0;
    }

    // World gravity direction (down = -Y_world in Y-up) expressed in camera optical coordinates.
    const Eigen::Vector3d gravity_cam = -cam.R.col(1);

    for (int j = 0; j < kNumBodyJoints; ++j) {
      if (!uv_views[v][j].allFinite()) {
        continue;
      }

      const double sign = (j < 6) ? 1.0 : -1.0;
      const Eigen::Vector3d flip(sign, 1.0, 1.0);
      const Eigen::Vector2d mirror(sign, 1.0);

      const double z_clamped = std::max(p_mm[j].z(), 100.0);
      const Eigen::Vector2d scale(z_clamped / fx, z_clamped / fy);
      const Eigen::Vector2d uv_norm(p_mm[j].x() / z_clamped, p_mm[j].y() / z_clamped);

      const int other = (j + 6) % 12;
      const std::array<int, 3> neighbor_indices = {kPrevJoint[j], kNextJoint[j], other};

      auto safe_score = [&](int idx) -> double {
        const double sc = score_views[v][idx];
        return std::isfinite(sc) ? sc : 0.0;
      };

      int f = 0;
      auto push = [&](double val) {
        if (!std::isfinite(val)) {
          val = 0.0;
        }
        feat(f++) = static_cast<float>(std::clamp(val, -3.0, 3.0));
      };

      // 1. Normalized camera coordinates (mirrored) + self/opposite scores.
      push(uv_norm.x() * mirror.x());
      push(uv_norm.y() * mirror.y());
      push((safe_score(j) - 0.6) * 4.0);
      push((safe_score(other) - 0.6) * 4.0);

      // 2. Relative 3D camera-frame vectors, scaled 2D offsets, and scores for prev, next, other.
      for (const int idx : neighbor_indices) {
        const Eigen::Vector3d d3 = (p_mm[idx] - p_mm[j]).cwiseProduct(flip) / 350.0;
        push(d3.x());
        push(d3.y());
        push(d3.z());

        Eigen::Vector2d d2 = Eigen::Vector2d::Zero();
        if (uv_views[v][idx].allFinite()) {
          d2 = (uv_views[v][idx] - uv_views[v][j]).cwiseProduct(scale).cwiseProduct(mirror) / 350.0;
        }
        push(d2.x());
        push(d2.y());
        push((safe_score(idx) - 0.6) * 4.0);
      }

      // 3. Six canonical body segment vectors in camera frame.
      for (const auto& [x_idx, y_idx] : kSkeletonPairs) {
        const int a = (j < 6) ? x_idx : (x_idx + 6) % 12;
        const int b = (j < 6) ? y_idx : (y_idx + 6) % 12;
        const Eigen::Vector3d seg = (p_mm[a] - p_mm[b]).cwiseProduct(flip) / 350.0;
        push(seg.x());
        push(seg.y());
        push(seg.z());
      }

      // 4. Gravity direction in camera frame (mirrored).
      const Eigen::Vector3d g_feat = gravity_cam.cwiseProduct(flip);
      push(g_feat.x());
      push(g_feat.y());
      push(g_feat.z());

      // Standardize and evaluate 43 -> h0 -> h1 -> 2 SiLU MLP.
      const auto& w = joints_[j];
      Eigen::VectorXf z = ((feat - w.mean).cwiseQuotient(w.sd)).cwiseMax(-4.0f).cwiseMin(4.0f);

      h0_act.noalias() = w.w0.transpose() * z + w.b0;
      for (Eigen::Index k = 0; k < h0_act.size(); ++k) {
        h0_act(k) = silu_clamped(h0_act(k));
      }

      h1_act.noalias() = w.w1.transpose() * h0_act + w.b1;
      for (Eigen::Index k = 0; k < h1_act.size(); ++k) {
        h1_act(k) = silu_clamped(h1_act(k));
      }

      const Eigen::Vector2f out_raw = w.w2.transpose() * h1_act + w.b2;
      Eigen::Vector2d delta_mm(static_cast<double>(out_raw.x()) * 25.0 * mirror.x(),
                               static_cast<double>(out_raw.y()) * 25.0 * mirror.y());

      const double norm_mm = delta_mm.norm();
      if (norm_mm > 80.0) {
        delta_mm *= (80.0 / norm_mm);
      }

      corrected[v][j] =
          uv_views[v][j] + Eigen::Vector2d(delta_mm.x() / scale.x(), delta_mm.y() / scale.y());
    }
  }

  return corrected;
}

std::array<double, kNumBodyJoints> body_bias_mlp::compute_self_occlusion(
    const camera_model_t& camera, const std::array<Eigen::Vector3d, kNumBodyJoints>& pose_m) {
  std::array<double, kNumBodyJoints> covered{};
  covered.fill(0.0);

  const Eigen::Vector3d pelvis = 0.5 * (pose_m[3] + pose_m[9]);
  const Eigen::Vector3d shoulders = 0.5 * (pose_m[0] + pose_m[6]);
  const Eigen::Vector3d spine = shoulders - pelvis;

  // Match np.arange(0, 1.5, 0.2) -> 8 samples: 0.0, 0.2, ..., 1.4.
  constexpr std::array<double, 8> kHeights = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4};

  for (int j = 0; j < kNumBodyJoints; ++j) {
    Eigen::Vector3d ray = pose_m[j] - camera.center;
    const double ray_len = std::max(0.001, ray.norm());
    ray /= ray_len;

    double cov = 0.0;
    for (const double h : kHeights) {
      const Eigen::Vector3d center = pelvis + h * spine;
      const Eigen::Vector3d disp = pose_m[j] - center;
      const double depth = disp.dot(ray);
      const double dist = (disp - depth * ray).norm();
      const double radius = (h <= 1.0) ? 0.145 : 0.105;
      const double inside = std::clamp((radius + 0.055 - dist) / 0.105, 0.0, 1.0);
      const double behind = std::clamp((depth - 0.045) / 0.120, 0.0, 1.0);
      cov = std::max(cov, inside * behind);
    }
    covered[j] = cov;
  }

  return covered;
}

void body_bias_mlp::apply_occlusion_and_relative_weights(
    const std::vector<camera_model_t>& cameras,
    const std::array<Eigen::Vector3d, kNumBodyJoints>& pose_m,
    std::vector<std::vector<double>>& io_scores, std::array<bool, kNumBodyJoints>& out_weak_pairs) {
  out_weak_pairs.fill(false);
  const size_t num_views = cameras.size();
  if (num_views == 0 || io_scores.size() != num_views) {
    return;
  }

  for (size_t v = 0; v < num_views; ++v) {
    if (io_scores[v].size() < kNumBodyJoints) {
      continue;
    }
    const auto occ = compute_self_occlusion(cameras[v], pose_m);
    for (int j = 0; j < kNumBodyJoints; ++j) {
      const double sc = std::isfinite(io_scores[v][j]) ? io_scores[v][j] : 0.0;
      io_scores[v][j] = sc * (1.0 - 0.5 * occ[j]);
    }
  }

  if (num_views < 2) {
    return;
  }

  std::vector<double> view_vals(num_views);
  for (int j = 0; j < kNumBodyJoints; ++j) {
    for (size_t v = 0; v < num_views; ++v) {
      const double sc =
          (j < static_cast<int>(io_scores[v].size()) && std::isfinite(io_scores[v][j]))
              ? io_scores[v][j]
              : 0.0;
      view_vals[v] = sc;
    }
    std::sort(view_vals.begin(), view_vals.end());
    const double runner_up = view_vals[num_views - 2];
    const bool weak = (runner_up <= 0.2) && (runner_up >= 0.05);
    out_weak_pairs[j] = weak;
    if (weak) {
      const double factor = 0.201 / std::max(0.05, runner_up);
      for (size_t v = 0; v < num_views; ++v) {
        if (j < static_cast<int>(io_scores[v].size())) {
          io_scores[v][j] *= factor;
        }
      }
    }
  }
}

}  // namespace stargazer::mvpose
