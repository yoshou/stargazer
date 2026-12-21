#include "robust_triangulation.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>

namespace stargazer::mvpose {

namespace {

constexpr double kMinScore = 0.2;
constexpr double kInitClampPx = 30.0;
constexpr double kCauchyScalePx = 15.0;
constexpr double kInlierCutoffPx = 40.0;
constexpr double kRefDepthMeters = 3.0;
constexpr double kMinDepthMeters = 0.1;
constexpr double kMinProjectDepthMeters = 0.001;
constexpr int kIrlsIterations = 6;

Eigen::Vector3d solve_weighted_dlt(const std::vector<Eigen::Matrix4d>& normals,
                                   const std::vector<double>& weights) {
  Eigen::Matrix4d H = Eigen::Matrix4d::Zero();
  for (size_t i = 0; i < normals.size(); ++i) {
    if (weights[i] > 0.0) {
      H.noalias() += weights[i] * normals[i];
    }
  }
  Eigen::Matrix3d A = H.topLeftCorner<3, 3>();
  A.diagonal().array() += 1e-7;
  const Eigen::Vector3d b = -H.topRightCorner<3, 1>();
  return A.ldlt().solve(b);
}

}  // namespace

triangulated_point_t triangulate_point(const std::vector<camera_model_t>& cameras,
                                       const std::vector<Eigen::Vector2d>& uv,
                                       const std::vector<double>& score) {
  triangulated_point_t out;
  const size_t n = cameras.size();
  if (n < 2 || uv.size() != n || (!score.empty() && score.size() != n)) {
    return out;
  }

  std::vector<uint8_t> good(n, 0);
  std::vector<double> base_weights(n, 0.0);
  std::vector<Eigen::Matrix<double, 3, 4>> P_scaled(n);
  std::vector<Eigen::Vector2d> uv_scaled(n, Eigen::Vector2d::Zero());
  std::vector<Eigen::Matrix4d> normals(n, Eigen::Matrix4d::Zero());

  int good_count = 0;
  for (size_t i = 0; i < n; ++i) {
    const double s = cameras[i].pixel_scale_1080;
    P_scaled[i] = cameras[i].P;
    P_scaled[i].row(0) *= s;
    P_scaled[i].row(1) *= s;

    const bool finite_uv = std::isfinite(uv[i].x()) && std::isfinite(uv[i].y());
    bool ok = finite_uv;
    double w = 1.0;
    if (!score.empty()) {
      const double sc = score[i];
      ok = ok && std::isfinite(sc) && (sc > kMinScore);
      w = ok ? (sc * sc) : 0.0;
    } else {
      w = ok ? 1.0 : 0.0;
    }

    if (ok) {
      good[i] = 1;
      ++good_count;
      base_weights[i] = w;
      uv_scaled[i] = uv[i] * s;
      Eigen::Matrix<double, 2, 4> A;
      A.row(0) = P_scaled[i].row(0) - uv_scaled[i].x() * P_scaled[i].row(2);
      A.row(1) = P_scaled[i].row(1) - uv_scaled[i].y() * P_scaled[i].row(2);
      normals[i].noalias() = A.transpose() * A;
    }
  }

  if (good_count < 2) {
    return out;
  }

  auto evaluate = [&](const Eigen::Vector3d& x, std::vector<double>& d2,
                      std::vector<double>& depth) {
    for (size_t i = 0; i < n; ++i) {
      const Eigen::Vector3d pix = P_scaled[i].leftCols<3>() * x + P_scaled[i].col(3);
      depth[i] = pix.z();
      const double denom = std::max(pix.z(), kMinProjectDepthMeters);
      const double du = pix.x() / denom - uv_scaled[i].x();
      const double dv = pix.y() / denom - uv_scaled[i].y();
      d2[i] = du * du + dv * dv;
    }
  };

  std::vector<double> d2(n, 0.0);
  std::vector<double> depth(n, 0.0);
  std::vector<double> pair_weights(n, 0.0);

  double best_cost = std::numeric_limits<double>::infinity();
  Eigen::Vector3d pos = Eigen::Vector3d::Zero();
  bool found_pair = false;

  const double init_clamp2 = kInitClampPx * kInitClampPx;
  for (size_t i = 0; i < n; ++i) {
    if (!good[i]) {
      continue;
    }
    for (size_t j = i + 1; j < n; ++j) {
      if (!good[j]) {
        continue;
      }
      std::fill(pair_weights.begin(), pair_weights.end(), 0.0);
      pair_weights[i] = base_weights[i];
      pair_weights[j] = base_weights[j];
      const Eigen::Vector3d cand = solve_weighted_dlt(normals, pair_weights);
      if (!cand.allFinite()) {
        continue;
      }
      evaluate(cand, d2, depth);
      if (depth[i] <= 0.0 || depth[j] <= 0.0) {
        continue;
      }
      double cost = 0.0;
      for (size_t k = 0; k < n; ++k) {
        if (good[k]) {
          cost += base_weights[k] * std::min(d2[k], init_clamp2);
        }
      }
      if (cost < best_cost) {
        best_cost = cost;
        pos = cand;
        found_pair = true;
      }
    }
  }

  if (!found_pair) {
    return out;
  }

  const double cauchy_scale2 = kCauchyScalePx * kCauchyScalePx;
  std::vector<double> irls_weights(n, 0.0);
  for (int iter = 0; iter < kIrlsIterations; ++iter) {
    evaluate(pos, d2, depth);
    for (size_t k = 0; k < n; ++k) {
      if (!good[k]) {
        irls_weights[k] = 0.0;
        continue;
      }
      const double depth_norm = kRefDepthMeters / std::max(depth[k], kMinDepthMeters);
      irls_weights[k] = base_weights[k] / (1.0 + d2[k] / cauchy_scale2) * depth_norm * depth_norm;
    }
    const Eigen::Vector3d next_pos = solve_weighted_dlt(normals, irls_weights);
    if (next_pos.allFinite()) {
      pos = next_pos;
    }
  }

  evaluate(pos, d2, depth);
  const double cutoff2 = kInlierCutoffPx * kInlierCutoffPx;
  uint32_t inliers = 0;
  double score_sum = 0.0;
  for (size_t k = 0; k < n; ++k) {
    if (good[k] && depth[k] > 0.0 && d2[k] < cutoff2) {
      ++inliers;
      score_sum += score.empty() ? 1.0 : score[k];
    }
  }

  if (inliers < 2 || !pos.allFinite()) {
    return out;
  }

  out.position = pos;
  out.inlier_views = inliers;
  out.confidence = static_cast<float>(score_sum / static_cast<double>(inliers));
  out.valid = true;
  return out;
}

std::vector<triangulated_point_t> triangulate_joints(
    const std::vector<camera_model_t>& cameras,
    const std::vector<std::vector<Eigen::Vector2d>>& uv_views,
    const std::vector<std::vector<double>>& score_views) {
  const size_t n = cameras.size();
  if (n < 2 || uv_views.size() != n) {
    return {};
  }
  const size_t num_joints = uv_views[0].size();
  std::vector<triangulated_point_t> results(num_joints);
  std::vector<Eigen::Vector2d> uv_j(n);
  std::vector<double> score_j;
  if (!score_views.empty()) {
    score_j.resize(n);
  }

  for (size_t j = 0; j < num_joints; ++j) {
    for (size_t v = 0; v < n; ++v) {
      uv_j[v] = (j < uv_views[v].size())
                    ? uv_views[v][j]
                    : Eigen::Vector2d::Constant(std::numeric_limits<double>::quiet_NaN());
      if (!score_views.empty()) {
        score_j[v] =
            (v < score_views.size() && j < score_views[v].size()) ? score_views[v][j] : 0.0;
      }
    }
    results[j] = triangulate_point(cameras, uv_j, score_j);
  }
  return results;
}

}  // namespace stargazer::mvpose
