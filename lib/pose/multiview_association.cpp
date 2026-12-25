#include "multiview_association.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace stargazer::mvpose {

std::vector<int> hungarian_assign(const Eigen::MatrixXd& cost) {
  const int rows = static_cast<int>(cost.rows());
  const int cols = static_cast<int>(cost.cols());
  if (rows == 0 || cols == 0) {
    return std::vector<int>(rows, -1);
  }

  // Standard Jonker-Volgenant / Hungarian O(N^2 M) algorithm; transpose if rows > cols.
  const bool transposed = rows > cols;
  const int n = transposed ? cols : rows;
  const int m = transposed ? rows : cols;

  auto get_cost = [&](int i, int j) -> double {
    return transposed ? cost(j - 1, i - 1) : cost(i - 1, j - 1);
  };

  std::vector<double> u(n + 1, 0.0);
  std::vector<double> v(m + 1, 0.0);
  std::vector<int> p(m + 1, 0);
  std::vector<int> way(m + 1, 0);

  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv(m + 1, std::numeric_limits<double>::infinity());
    std::vector<uint8_t> used(m + 1, 0);

    do {
      used[j0] = 1;
      const int i0 = p[j0];
      double delta = std::numeric_limits<double>::infinity();
      int j1 = 0;
      for (int j = 1; j <= m; ++j) {
        if (!used[j]) {
          const double cur = get_cost(i0, j) - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }
      }
      for (int j = 0; j <= m; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }
      j0 = j1;
    } while (p[j0] != 0);

    do {
      const int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
  }

  std::vector<int> result(rows, -1);
  for (int j = 1; j <= m; ++j) {
    if (p[j] > 0) {
      if (transposed) {
        result[j - 1] = p[j] - 1;
      } else {
        result[p[j] - 1] = j - 1;
      }
    }
  }
  return result;
}

std::vector<Eigen::Vector3d> pelvis_proposals(
    const std::vector<camera_model_t>& cameras,
    const std::vector<std::vector<view_pose2d_t>>& view_detections,
    const association_config_t& config) {
  const size_t num_views = cameras.size();
  if (num_views < 2 || view_detections.size() != num_views) {
    return {};
  }

  struct ray_obs_t {
    size_t view_idx = 0;
    Eigen::Vector3d origin = Eigen::Vector3d::Zero();
    Eigen::Vector3d dir = Eigen::Vector3d::UnitZ();
    double score = 0.0;
  };

  std::vector<ray_obs_t> obs;
  for (size_t v = 0; v < num_views; ++v) {
    for (const auto& det : view_detections[v]) {
      const Eigen::Vector2d l_hip = det.keypoints[11];
      const Eigen::Vector2d r_hip = det.keypoints[12];
      const double mid_score = 0.5 * (det.scores[11] + det.scores[12]);
      if (!l_hip.allFinite() || !r_hip.allFinite() || mid_score <= config.min_hip_score) {
        continue;
      }
      const Eigen::Vector2d mid = 0.5 * (l_hip + r_hip);
      ray_obs_t r;
      r.view_idx = v;
      r.origin = cameras[v].center;
      r.dir = cameras[v].ray_direction(mid);
      r.score = mid_score;
      obs.push_back(r);
    }
  }

  if (obs.size() < 2) {
    return {};
  }

  // Generate candidate midpoints from cross-view non-parallel ray pairs.
  std::vector<Eigen::Vector3d> candidates;
  for (size_t a = 0; a < obs.size(); ++a) {
    for (size_t b = a + 1; b < obs.size(); ++b) {
      if (obs[a].view_idx == obs[b].view_idx) {
        continue;
      }
      const double par = obs[a].dir.dot(obs[b].dir);
      if (std::abs(par) >= config.max_parallel_cos) {
        continue;
      }
      const double denom = 1.0 - par * par;
      const Eigen::Vector3d w = obs[b].origin - obs[a].origin;
      const double s = (w.dot(obs[a].dir) - par * w.dot(obs[b].dir)) / denom;
      const double t = s * par - w.dot(obs[b].dir);
      if (s <= 0.0 || t <= 0.0) {
        continue;
      }
      const Eigen::Vector3d xa = obs[a].origin + s * obs[a].dir;
      const Eigen::Vector3d xb = obs[b].origin + t * obs[b].dir;
      if ((xa - xb).norm() >= config.max_ray_gap_m) {
        continue;
      }
      const Eigen::Vector3d cand = 0.5 * (xa + xb);
      const double horiz_radius = std::hypot(cand.x(), cand.z());
      if (cand.y() <= config.min_pelvis_y_m || cand.y() >= config.max_pelvis_y_m ||
          horiz_radius >= config.max_horizontal_radius_m) {
        continue;
      }
      candidates.push_back(cand);
    }
  }

  if (candidates.empty()) {
    return {};
  }

  const size_t num_cands = candidates.size();
  const size_t num_obs = obs.size();
  const double inv_sigma = 1.0 / config.affinity_sigma_m;

  std::vector<std::vector<double>> affinity(num_cands, std::vector<double>(num_obs, 0.0));
  std::vector<std::vector<double>> per_view(num_cands, std::vector<double>(num_views, 0.0));
  std::vector<double> support(num_cands, 0.0);

  for (size_t c = 0; c < num_cands; ++c) {
    for (size_t k = 0; k < num_obs; ++k) {
      const Eigen::Vector3d delta = candidates[c] - obs[k].origin;
      const Eigen::Vector3d perp = delta - delta.dot(obs[k].dir) * obs[k].dir;
      const double dev = perp.norm();
      const double score_weight = std::clamp(obs[k].score / 0.6, 0.55, 1.0);
      const double aff = std::exp(-0.5 * (dev * inv_sigma) * (dev * inv_sigma)) * score_weight;
      affinity[c][k] = aff;
      if (aff > per_view[c][obs[k].view_idx]) {
        per_view[c][obs[k].view_idx] = aff;
      }
    }
    support[c] = std::accumulate(per_view[c].begin(), per_view[c].end(), 0.0);
  }

  std::vector<size_t> order(num_cands);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](size_t a, size_t b) { return support[a] > support[b]; });

  const double min_support = std::max(1.45, static_cast<double>(num_views) * 0.30);
  std::vector<Eigen::Vector3d> chosen;
  std::vector<uint8_t> used(num_obs, 0);

  for (const size_t idx_c : order) {
    if (support[idx_c] < min_support) {
      break;
    }
    bool suppressed = false;
    for (const auto& pt : chosen) {
      if ((candidates[idx_c] - pt).norm() < config.nms_radius_m) {
        suppressed = true;
        break;
      }
    }
    if (suppressed) {
      continue;
    }

    // Refine from the single strongest unused inlier in each camera.
    std::vector<size_t> inlier_obs;
    double aff_sum = 0.0;
    for (size_t v = 0; v < num_views; ++v) {
      if (per_view[idx_c][v] <= config.min_view_affinity) {
        continue;
      }
      double best_aff = -1.0;
      size_t best_k = num_obs;
      for (size_t k = 0; k < num_obs; ++k) {
        if (obs[k].view_idx == v && affinity[idx_c][k] > best_aff) {
          best_aff = affinity[idx_c][k];
          best_k = k;
        }
      }
      if (best_k < num_obs && !used[best_k]) {
        inlier_obs.push_back(best_k);
        aff_sum += affinity[idx_c][best_k];
      }
    }

    if (inlier_obs.size() < 2 || aff_sum < min_support) {
      continue;
    }

    Eigen::Matrix3d A = Eigen::Matrix3d::Zero();
    Eigen::Vector3d rhs = Eigen::Vector3d::Zero();
    for (const size_t k : inlier_obs) {
      const double w = affinity[idx_c][k] * affinity[idx_c][k];
      const Eigen::Matrix3d proj =
          (Eigen::Matrix3d::Identity() - obs[k].dir * obs[k].dir.transpose()) * w;
      A.noalias() += proj;
      rhs.noalias() += proj * obs[k].origin;
    }
    const Eigen::Vector3d center = A.ldlt().solve(rhs);
    if (center.allFinite() && (center - candidates[idx_c]).norm() < config.refine_max_shift_m) {
      chosen.push_back(center);
      for (const size_t k : inlier_obs) {
        used[k] = 1;
      }
    }
  }

  return chosen;
}

namespace {

// Each unambiguous ray supplies a reference crop for its person in other cameras.
// Compute the references before changing any cost, so camera traversal order cannot matter.
void refine_ambiguous_costs(std::vector<Eigen::MatrixXd>& costs, const association_config_t& config,
                            const appearance_query& appearance) {
  if (costs.empty() || config.affinity_sigma_m <= 0) return;
  const int people = costs.front().rows();
  std::vector<std::vector<int>> anchors(people);
  std::vector<int> offsets;
  std::vector<std::vector<int>> ambiguous(costs.size());
  int n = 0;
  for (size_t v = 0; v < costs.size(); ++v) {
    const auto& distances = costs[v];
    offsets.push_back(n);
    const auto valid = (distances.array() < config.assign_gate_m).eval();
    const auto contested = (valid.colwise().count() > 1).eval();
    for (int p = 0; p < people; ++p) {
      if ((valid.row(p) && contested).any()) {
        ambiguous[v].push_back(p);
        continue;
      }
      // Duplicate boxes for just one person do not constitute an inter-person conflict.
      if (valid.row(p).count() != 1) continue;
      Eigen::Index d;
      distances.row(p).minCoeff(&d);
      anchors[p].push_back(n + d);
    }
    n += distances.cols();
  }

  Eigen::MatrixXf affinity;
  for (size_t v = 0; v < costs.size(); ++v) {
    const auto& rows = ambiguous[v];
    if (rows.empty() ||
        std::any_of(rows.begin(), rows.end(), [&](int p) { return anchors[p].empty(); }))
      continue;
    if (!affinity.size()) {
      affinity = appearance();
      if (affinity.rows() != n || affinity.cols() != n || !affinity.allFinite() ||
          affinity.minCoeff() < 0 || affinity.maxCoeff() > 1)
        return;
    }
    for (int p : rows) {
      for (int d = 0; d < costs[v].cols(); ++d) {
        double& distance = costs[v](p, d);
        if (distance >= config.assign_gate_m) continue;
        double similarity = 0;
        for (int ref : anchors[p]) similarity += affinity(ref, offsets[v] + d);
        similarity /= anchors[p].size();
        // MVPose geometric-mean fusion. Reuse the spatial scale of pelvis-ray voting.
        const double z = distance / config.affinity_sigma_m;
        const double geometry = std::exp(-0.5 * z * z);
        distance = 1.0 - std::sqrt(geometry * similarity);
      }
    }
  }
}

}  // namespace

std::vector<associated_person_t> associate_single_frame(
    const std::vector<camera_model_t>& cameras,
    const std::vector<std::vector<view_pose2d_t>>& view_detections,
    const association_config_t& config, const appearance_query& appearance) {
  const auto centers = pelvis_proposals(cameras, view_detections, config);
  if (centers.empty()) {
    return {};
  }

  const size_t num_people = centers.size();
  const size_t num_views = cameras.size();

  std::vector<associated_person_t> results(num_people);
  for (size_t p = 0; p < num_people; ++p) {
    results[p].pelvis_center = centers[p];
    results[p].view_detection_ids.assign(num_views, -1);
  }

  constexpr double kLargeCost = 1e5;
  const auto assign_view = [&](size_t v, const Eigen::MatrixXd& cost) {
    const auto assign = hungarian_assign(cost);
    for (size_t p = 0; p < num_people; ++p) {
      const int d = assign[p];
      if (d >= 0 && cost(static_cast<Eigen::Index>(p), d) < kLargeCost) {
        results[p].view_detection_ids[v] = d;
      }
    }
  };

  // Keep the geometry-only path per view. Only appearance matching needs all views at once.
  const bool use_appearance = config.enable_appearance_association && appearance && num_people > 1;
  std::vector<Eigen::MatrixXd> costs;
  if (use_appearance) costs.reserve(num_views);
  for (size_t v = 0; v < num_views; ++v) {
    const size_t num_dets = view_detections[v].size();
    if (num_dets == 0) {
      if (use_appearance) costs.emplace_back(num_people, 0);
      continue;
    }
    Eigen::MatrixXd cost = Eigen::MatrixXd::Constant(num_people, num_dets, kLargeCost);
    const double fx = cameras[v].K(0, 0);

    for (size_t p = 0; p < num_people; ++p) {
      double depth = 0.0;
      const Eigen::Vector2d expected = cameras[v].project(centers[p], &depth);
      if (depth <= 0.0 || fx <= 0.0) {
        continue;
      }
      for (size_t d = 0; d < num_dets; ++d) {
        const auto& det = view_detections[v][d];
        const double mid_score = 0.5 * (det.scores[11] + det.scores[12]);
        if (mid_score <= config.min_assign_score) {
          continue;
        }
        const Eigen::Vector2d mid = 0.5 * (det.keypoints[11] + det.keypoints[12]);
        if (!mid.allFinite()) {
          continue;
        }
        const double dist_m = (mid - expected).norm() * depth / fx;
        if (dist_m < config.assign_gate_m) {
          cost(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(d)) = dist_m;
        }
      }
    }
    if (use_appearance) {
      costs.push_back(std::move(cost));
    } else {
      assign_view(v, cost);
    }
  }

  if (use_appearance) {
    refine_ambiguous_costs(costs, config, appearance);
    for (size_t v = 0; v < num_views; ++v) assign_view(v, costs[v]);
  }

  return results;
}

void check_chain_consistency(const std::vector<camera_model_t>& cameras,
                             const std::vector<std::vector<Eigen::Vector2d>>& body_uv_views,
                             const std::vector<std::vector<double>>& body_score_views,
                             std::vector<triangulated_point_t>& out_initial_raw,
                             std::vector<std::vector<double>>& out_filtered_scores,
                             std::vector<bool>& out_consistent_views, double chain_gate_m) {
  const size_t num_views = cameras.size();
  out_initial_raw = triangulate_joints(cameras, body_uv_views, body_score_views);
  out_filtered_scores = body_score_views;
  out_consistent_views.assign(num_views, false);

  for (size_t v = 0; v < num_views; ++v) {
    const double fx = cameras[v].K(0, 0);
    int hits = 0;
    int finite_count = 0;
    for (size_t j = 0; j < out_initial_raw.size(); ++j) {
      if (!out_initial_raw[j].valid || j >= body_uv_views[v].size() ||
          !body_uv_views[v][j].allFinite()) {
        continue;
      }
      double depth = 0.0;
      const Eigen::Vector2d proj = cameras[v].project(out_initial_raw[j].position, &depth);
      if (depth <= 0.0 || fx <= 0.0) {
        continue;
      }
      ++finite_count;
      const double gap_m = (proj - body_uv_views[v][j]).norm() * depth / fx;
      if (gap_m < chain_gate_m) {
        ++hits;
      }
    }

    const double required = std::max(3.0, 0.5 * static_cast<double>(finite_count));
    const bool active = static_cast<double>(hits) >= required;
    out_consistent_views[v] = active;
    if (!active) {
      std::fill(out_filtered_scores[v].begin(), out_filtered_scores[v].end(), 0.0);
    }
  }
}

}  // namespace stargazer::mvpose
