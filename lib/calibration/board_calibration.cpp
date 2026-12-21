#include "board_calibration.hpp"

#include <spdlog/spdlog.h>

#include <Eigen/Dense>
#include <Eigen/SVD>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <opencv2/calib3d.hpp>

namespace stargazer::calibration {

namespace {

constexpr int kCamWidth = 14;  // 3 rot + 3 trans + 7 lens (f,cx,cy,k1,k2,p1,p2) + 1 delay_ms

Eigen::Matrix3d skew(const Eigen::Vector3d& v) {
  Eigen::Matrix3d m;
  m << 0.0, -v.z(), v.y(), v.z(), 0.0, -v.x(), -v.y(), v.x(), 0.0;
  return m;
}

Eigen::Matrix3d so3_exp(const Eigen::Vector3d& w) {
  const double theta = w.norm();
  if (theta < 1e-12) {
    return Eigen::Matrix3d::Identity() + skew(w);
  }
  const Eigen::Matrix3d K = skew(w / theta);
  return Eigen::Matrix3d::Identity() + std::sin(theta) * K + (1.0 - std::cos(theta)) * (K * K);
}

struct projected_point_t {
  Eigen::Vector2d uv;
  Eigen::Matrix<double, 2, 3> jac_xyz;
  Eigen::Matrix<double, 2, 7> jac_intr;
};

projected_point_t project_point(const Eigen::Vector3d& x, const Eigen::Matrix<double, 8, 1>& lens) {
  const double f = lens(0);
  const double cx = lens(1);
  const double cy = lens(2);
  const double k1 = lens(3);
  const double k2 = lens(4);
  const double p1 = lens(5);
  const double p2 = lens(6);

  const double z = (std::abs(x.z()) > 1e-6) ? x.z() : 1e-6;
  const double a = x.x() / z;
  const double b = x.y() / z;
  const double r = a * a + b * b;
  const double d = 1.0 + k1 * r + k2 * r * r;

  const double u = a * d + 2.0 * p1 * a * b + p2 * (r + 2.0 * a * a);
  const double v = b * d + 2.0 * p2 * a * b + p1 * (r + 2.0 * b * b);

  projected_point_t out;
  out.uv = Eigen::Vector2d(u * f + cx, v * f + cy);

  out.jac_intr << u, 1.0, 0.0, f * a * r, f * a * r * r, f * 2.0 * a * b, f * (r + 2.0 * a * a), v,
      0.0, 1.0, f * b * r, f * b * r * r, f * (r + 2.0 * b * b), f * 2.0 * a * b;

  const double g = 2.0 * k1 + 4.0 * k2 * r;
  const double aa = d + a * a * g + 2.0 * p1 * b + 6.0 * p2 * a;
  const double ab = a * b * g + 2.0 * p1 * a + 2.0 * p2 * b;
  const double bb = d + b * b * g + 6.0 * p1 * b + 2.0 * p2 * a;

  const double scale = f / z;
  out.jac_xyz << aa * scale, ab * scale, (-a * aa - b * ab) * scale, ab * scale, bb * scale,
      (-a * ab - b * bb) * scale;
  return out;
}

struct resampled_grid_t {
  std::vector<double> times_s;
  // [frame][cam][18]
  std::vector<std::vector<std::array<Eigen::Vector2d, kBoardPoints>>> obs;
  std::vector<std::vector<std::array<Eigen::Vector2d, kBoardPoints>>> vel;
  std::vector<std::vector<bool>> valid;
};

resampled_grid_t resample_tracks(const std::vector<board_observation_track_t>& tracks,
                                 const board_calibration_config_t& config) {
  resampled_grid_t out;
  const size_t num_cams = tracks.size();
  if (num_cams < 2) {
    return out;
  }

  double t_min = std::numeric_limits<double>::infinity();
  double t_max = -std::numeric_limits<double>::infinity();
  for (const auto& tr : tracks) {
    if (!tr.timestamps_ms.empty()) {
      t_min = std::min(t_min, tr.timestamps_ms.front());
      t_max = std::max(t_max, tr.timestamps_ms.back());
    }
  }
  if (!std::isfinite(t_min) || !std::isfinite(t_max) || t_max <= t_min + 36.0) {
    return out;
  }

  for (double t = t_min + 36.0; t < t_max; t += config.sample_interval_ms) {
    std::vector<std::array<Eigen::Vector2d, kBoardPoints>> frame_obs(num_cams);
    std::vector<std::array<Eigen::Vector2d, kBoardPoints>> frame_vel(num_cams);
    std::vector<bool> frame_valid(num_cams, false);
    int valid_cams = 0;

    for (size_t c = 0; c < num_cams; ++c) {
      const auto& ts = tracks[c].timestamps_ms;
      const auto& pts = tracks[c].points;
      if (ts.size() < 2) {
        continue;
      }
      auto it = std::lower_bound(ts.begin(), ts.end(), t);
      size_t j = static_cast<size_t>(std::distance(ts.begin(), it));
      j = std::clamp<size_t>(j, 1, ts.size() - 1);
      const double dt = ts[j] - ts[j - 1];
      if (dt <= 0.0 || dt >= config.max_interp_gap_ms) {
        continue;
      }
      const double a = (t - ts[j - 1]) / dt;
      if (a < 0.0 || a > 1.0) {
        continue;
      }
      for (int k = 0; k < kBoardPoints; ++k) {
        frame_obs[c][k] = pts[j - 1][k] + a * (pts[j][k] - pts[j - 1][k]);
        frame_vel[c][k] = (pts[j][k] - pts[j - 1][k]) / dt;
      }
      frame_valid[c] = true;
      ++valid_cams;
    }

    if (valid_cams >= 2) {
      out.times_s.push_back((t - t_min) * 0.001);
      out.obs.push_back(std::move(frame_obs));
      out.vel.push_back(std::move(frame_vel));
      out.valid.push_back(std::move(frame_valid));
    }
  }
  return out;
}

void triangulate_board_poses(
    const std::array<Eigen::Vector3d, kBoardPoints>& board, const std::vector<Eigen::Matrix3d>& rot,
    const std::vector<Eigen::Vector3d>& t_mm, const std::vector<Eigen::Matrix<double, 8, 1>>& lens,
    const std::vector<std::vector<std::array<Eigen::Vector2d, kBoardPoints>>>& obs,
    const std::vector<std::vector<bool>>& valid, std::vector<Eigen::Matrix3d>& out_board_rot,
    std::vector<Eigen::Vector3d>& out_board_center) {
  const size_t num_frames = obs.size();
  const size_t num_cams = rot.size();
  out_board_rot.resize(num_frames, Eigen::Matrix3d::Identity());
  out_board_center.resize(num_frames, Eigen::Vector3d::Zero());

  std::vector<Eigen::Vector3d> centers(num_cams);
  std::vector<cv::Mat> cv_K(num_cams), cv_dist(num_cams);
  for (size_t c = 0; c < num_cams; ++c) {
    centers[c] = -rot[c].transpose() * t_mm[c];
    cv_K[c] = (cv::Mat_<double>(3, 3) << lens[c](0), 0.0, lens[c](1), 0.0, lens[c](0), lens[c](2),
               0.0, 0.0, 1.0);
    cv_dist[c] = (cv::Mat_<double>(4, 1) << lens[c](3), lens[c](4), lens[c](5), lens[c](6));
  }

  Eigen::Matrix<double, 3, kBoardPoints> B;
  for (int k = 0; k < kBoardPoints; ++k) {
    B.col(k) = board[k];
  }

  for (size_t f = 0; f < num_frames; ++f) {
    std::array<Eigen::Matrix3d, kBoardPoints> A;
    std::array<Eigen::Vector3d, kBoardPoints> rhs;
    for (int k = 0; k < kBoardPoints; ++k) {
      A[k].setZero();
      rhs[k].setZero();
    }

    for (size_t c = 0; c < num_cams; ++c) {
      if (!valid[f][c]) {
        continue;
      }
      std::vector<cv::Point2d> src(kBoardPoints), undist(kBoardPoints);
      for (int k = 0; k < kBoardPoints; ++k) {
        src[k] = cv::Point2d(obs[f][c][k].x(), obs[f][c][k].y());
      }
      cv::undistortPoints(src, undist, cv_K[c], cv_dist[c]);
      for (int k = 0; k < kBoardPoints; ++k) {
        Eigen::Vector3d ray = rot[c].transpose() * Eigen::Vector3d(undist[k].x, undist[k].y, 1.0);
        ray.normalize();
        const Eigen::Matrix3d proj = Eigen::Matrix3d::Identity() - ray * ray.transpose();
        A[k].noalias() += proj;
        rhs[k].noalias() += proj * centers[c];
      }
    }

    Eigen::Matrix<double, 3, kBoardPoints> P;
    for (int k = 0; k < kBoardPoints; ++k) {
      P.col(k) = (A[k] + Eigen::Matrix3d::Identity() * 1e-9).ldlt().solve(rhs[k]);
    }

    const Eigen::Vector3d mean = P.rowwise().mean();
    const Eigen::Matrix3d M = (P.colwise() - mean) * B.transpose();
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix3d U = svd.matrixU();
    const Eigen::Matrix3d V = svd.matrixV();
    if ((U * V.transpose()).determinant() < 0.0) {
      U.col(2) *= -1.0;
    }
    out_board_rot[f] = U * V.transpose();
    out_board_center[f] = mean;
  }
}

}  // namespace

std::array<Eigen::Vector3d, kBoardPoints> make_asymmetric_board_mm(double half_pitch_mm) {
  std::array<Eigen::Vector3d, kBoardPoints> pts;
  Eigen::Vector3d mean = Eigen::Vector3d::Zero();
  int idx = 0;
  for (int r = 0; r < 9; ++r) {
    for (int c = 0; c < 2; ++c) {
      pts[idx] =
          Eigen::Vector3d((2 * c + (r % 2) - 1.5) * half_pitch_mm, 0.0, (4 - r) * half_pitch_mm);
      mean += pts[idx];
      ++idx;
    }
  }
  mean /= static_cast<double>(kBoardPoints);
  for (auto& p : pts) {
    p -= mean;
  }
  return pts;
}

bool initialize_board_poses_ippe(
    const std::vector<double>& focal_estimates,
    const std::vector<std::array<Eigen::Vector2d, kBoardPoints>>& axis_obs,
    const std::vector<relative_rotation_prior_t>& relative_priors,
    const board_calibration_config_t& config, std::vector<Eigen::Matrix3d>& out_rot,
    std::vector<Eigen::Vector3d>& out_t_mm, std::vector<Eigen::Matrix<double, 8, 1>>& out_lens) {
  const size_t num_cams = focal_estimates.size();
  if (num_cams < 2 || axis_obs.size() != num_cams) {
    return false;
  }

  const auto board = make_asymmetric_board_mm(config.half_pitch_mm);
  std::vector<cv::Point3f> obj_pts(kBoardPoints);
  for (int k = 0; k < kBoardPoints; ++k) {
    obj_pts[k] = cv::Point3f(static_cast<float>(board[k].x()), static_cast<float>(board[k].y()),
                             static_cast<float>(board[k].z()));
  }

  const double cx0 = 0.5 * static_cast<double>(config.image_width);
  const double cy0 = 0.5 * static_cast<double>(config.image_height);

  std::vector<std::vector<std::pair<Eigen::Matrix3d, Eigen::Vector3d>>> candidates(num_cams);
  for (size_t c = 0; c < num_cams; ++c) {
    std::vector<cv::Point2f> img_pts(kBoardPoints);
    for (int k = 0; k < kBoardPoints; ++k) {
      img_pts[k] = cv::Point2f(static_cast<float>(axis_obs[c][k].x()),
                               static_cast<float>(axis_obs[c][k].y()));
    }
    cv::Mat K = (cv::Mat_<double>(3, 3) << focal_estimates[c], 0.0, cx0, 0.0, focal_estimates[c],
                 cy0, 0.0, 0.0, 1.0);
    std::vector<cv::Mat> rvecs, tvecs;
    const int nsol = cv::solvePnPGeneric(obj_pts, img_pts, K, cv::noArray(), rvecs, tvecs, false,
                                         cv::SOLVEPNP_IPPE);
    if (nsol <= 0) {
      return false;
    }
    for (int s = 0; s < nsol; ++s) {
      cv::Mat R_cv;
      cv::Rodrigues(rvecs[s], R_cv);
      Eigen::Matrix3d R;
      Eigen::Vector3d t;
      for (int r = 0; r < 3; ++r) {
        for (int col = 0; col < 3; ++col) {
          R(r, col) = R_cv.at<double>(r, col);
        }
        t(r) = tvecs[s].at<double>(r);
      }
      candidates[c].emplace_back(R, t);
    }
  }

  // Choose the combination minimizing disagreement with relative rotation priors.
  std::vector<size_t> best_choice(num_cams, 0);
  if (!relative_priors.empty() && num_cams <= 12) {
    double best_err = std::numeric_limits<double>::infinity();
    std::vector<size_t> cur(num_cams, 0);

    std::function<void(size_t)> search = [&](size_t idx) {
      if (idx == num_cams) {
        double err = 0.0;
        for (const auto& pr : relative_priors) {
          const Eigen::Matrix3d& Ri = candidates[pr.cam_i][cur[pr.cam_i]].first;
          const Eigen::Matrix3d& Rj = candidates[pr.cam_j][cur[pr.cam_j]].first;
          err += pr.weight * (Rj * Ri.transpose() - pr.rel_rot).norm();
        }
        if (err < best_err) {
          best_err = err;
          best_choice = cur;
        }
        return;
      }
      for (size_t s = 0; s < candidates[idx].size(); ++s) {
        cur[idx] = s;
        search(idx + 1);
      }
    };
    search(0);
  }

  out_rot.resize(num_cams);
  out_t_mm.resize(num_cams);
  out_lens.resize(num_cams);
  for (size_t c = 0; c < num_cams; ++c) {
    out_rot[c] = candidates[c][best_choice[c]].first;
    out_t_mm[c] = candidates[c][best_choice[c]].second;
    out_lens[c] << focal_estimates[c], cx0, cy0, 0.0, 0.0, 0.0, 0.0, 0.0;
  }
  return true;
}

board_calibration_result_t calibrate_cameras_from_board(
    const std::vector<std::string>& camera_names, const std::vector<double>& focal_estimates,
    const std::vector<std::array<Eigen::Vector2d, kBoardPoints>>& axis_obs,
    const std::vector<board_observation_track_t>& moving_tracks,
    const std::vector<relative_rotation_prior_t>& relative_priors,
    const board_calibration_config_t& config) {
  board_calibration_result_t result;
  const size_t num_cams = camera_names.size();
  if (num_cams < 2 || focal_estimates.size() != num_cams || axis_obs.size() != num_cams ||
      moving_tracks.size() != num_cams) {
    return result;
  }

  std::vector<Eigen::Matrix3d> rot;
  std::vector<Eigen::Vector3d> t_mm;
  std::vector<Eigen::Matrix<double, 8, 1>> lens;
  if (!initialize_board_poses_ippe(focal_estimates, axis_obs, relative_priors, config, rot, t_mm,
                                   lens)) {
    spdlog::error("board_calibration: IPPE initialization failed");
    return result;
  }

  const auto prior_lens = lens;
  const auto board = make_asymmetric_board_mm(config.half_pitch_mm);
  const auto grid = resample_tracks(moving_tracks, config);

  // Split 80% train / 20% validation by second bucket ((int(t) % 5) == 4), matching
  // rgb/calibrate.py.
  std::vector<std::vector<std::array<Eigen::Vector2d, kBoardPoints>>> train_obs, train_vel;
  std::vector<std::vector<bool>> train_valid;
  std::vector<std::vector<std::array<Eigen::Vector2d, kBoardPoints>>> val_obs, val_vel;
  std::vector<std::vector<bool>> val_valid;

  for (size_t f = 0; f < grid.times_s.size(); ++f) {
    if ((static_cast<int>(grid.times_s[f]) % 5) == 4) {
      val_obs.push_back(grid.obs[f]);
      val_vel.push_back(grid.vel[f]);
      val_valid.push_back(grid.valid[f]);
    } else {
      train_obs.push_back(grid.obs[f]);
      train_vel.push_back(grid.vel[f]);
      train_valid.push_back(grid.valid[f]);
    }
  }
  result.train_frames = static_cast<int>(train_obs.size());
  result.validation_frames = static_cast<int>(val_obs.size());
  if (train_obs.empty()) {
    spdlog::error("board_calibration: no valid multi-view moving board frames");
    return result;
  }

  std::vector<Eigen::Matrix3d> board_rot;
  std::vector<Eigen::Vector3d> board_center;
  triangulate_board_poses(board, rot, t_mm, lens, train_obs, train_valid, board_rot, board_center);

  const size_t n_frames = train_obs.size();
  const int total_cam_params = static_cast<int>(num_cams) * kCamWidth;

  for (int step = 0; step < config.ba_iterations; ++step) {
    const double limit = std::max(0.7, 20.0 * std::pow(0.80, step));
    Eigen::MatrixXd H = Eigen::MatrixXd::Zero(total_cam_params, total_cam_params);
    Eigen::VectorXd a = Eigen::VectorXd::Zero(total_cam_params);
    std::vector<Eigen::Matrix<double, 6, 6>> G(n_frames, Eigen::Matrix<double, 6, 6>::Zero());
    std::vector<Eigen::MatrixXd> B(n_frames, Eigen::MatrixXd::Zero(6, total_cam_params));
    std::vector<Eigen::Matrix<double, 6, 1>> b(n_frames, Eigen::Matrix<double, 6, 1>::Zero());

    for (size_t c = 0; c < num_cams; ++c) {
      const int q = static_cast<int>(c) * kCamWidth;
      Eigen::Matrix<double, kCamWidth, kCamWidth> Hcc =
          Eigen::Matrix<double, kCamWidth, kCamWidth>::Zero();
      Eigen::Matrix<double, kCamWidth, 1> ac = Eigen::Matrix<double, kCamWidth, 1>::Zero();

      // Anchor frame: stationary axis board at identity pose (weight = 5.0).
      for (int k = 0; k < kBoardPoints; ++k) {
        const Eigen::Vector3d x_cam = rot[c] * board[k] + t_mm[c];
        const auto pr = project_point(x_cam, lens[c]);
        const Eigen::Vector2d err = pr.uv - axis_obs[c][k];
        const double w = 5.0;

        Eigen::Matrix<double, 2, kCamWidth> jc;
        jc.block<2, 3>(0, 0) = pr.jac_xyz * (-skew(x_cam - t_mm[c]));
        jc.block<2, 3>(0, 3) = pr.jac_xyz;
        jc.block<2, 7>(0, 6) = pr.jac_intr;
        jc.col(13).setZero();
        jc *= w;

        const Eigen::Vector2d res = err * w;
        Hcc.noalias() += jc.transpose() * jc;
        ac.noalias() += jc.transpose() * res;
      }

      // Moving board observations.
      for (size_t f = 0; f < n_frames; ++f) {
        if (!train_valid[f][c]) {
          continue;
        }
        Eigen::Matrix<double, 6, 6> Gf = Eigen::Matrix<double, 6, 6>::Zero();
        Eigen::Matrix<double, 6, kCamWidth> Bfc = Eigen::Matrix<double, 6, kCamWidth>::Zero();
        Eigen::Matrix<double, 6, 1> bf = Eigen::Matrix<double, 6, 1>::Zero();

        for (int k = 0; k < kBoardPoints; ++k) {
          const Eigen::Vector3d rel = board_rot[f] * board[k];
          const Eigen::Vector3d world = rel + board_center[f];
          const Eigen::Vector3d x_cam = rot[c] * world + t_mm[c];
          const auto pr = project_point(x_cam, lens[c]);
          const Eigen::Vector2d flow = train_vel[f][c][k];
          const Eigen::Vector2d err = pr.uv - train_obs[f][c][k] - flow * lens[c](7);
          const double w = 1.0 / std::sqrt(1.0 + err.squaredNorm() / (limit * limit));

          Eigen::Matrix<double, 2, kCamWidth> jc;
          jc.block<2, 3>(0, 0) = pr.jac_xyz * (-skew(x_cam - t_mm[c]));
          jc.block<2, 3>(0, 3) = pr.jac_xyz;
          jc.block<2, 7>(0, 6) = pr.jac_intr;
          jc.col(13) = -flow;
          jc *= w;

          const Eigen::Matrix<double, 2, 3> D = (pr.jac_xyz * rot[c]) * w;
          Eigen::Matrix<double, 2, 6> jb;
          jb.block<2, 3>(0, 0) = D * (-skew(rel));
          jb.block<2, 3>(0, 3) = D;

          const Eigen::Vector2d res = err * w;
          Hcc.noalias() += jc.transpose() * jc;
          ac.noalias() += jc.transpose() * res;
          Gf.noalias() += jb.transpose() * jb;
          Bfc.noalias() += jb.transpose() * jc;
          bf.noalias() += jb.transpose() * res;
        }

        G[f].noalias() += Gf;
        B[f].block<6, kCamWidth>(0, q).noalias() += Bfc;
        b[f].noalias() += bf;
      }

      // Lens and clock offset Gaussian prior (pins camera 0 delay to 0).
      Eigen::Matrix<double, 8, 1> sd;
      sd << 40.0, 18.0, 18.0, 0.12, 0.08, 0.012, 0.012, (c == 0 ? 0.001 : 15.0);
      for (int k = 0; k < 8; ++k) {
        const double inv_var = 1.0 / (sd(k) * sd(k));
        Hcc(6 + k, 6 + k) += inv_var;
        ac(6 + k) += inv_var * (lens[c](k) - prior_lens[c](k));
      }

      H.block<kCamWidth, kCamWidth>(q, q) = Hcc;
      a.segment<kCamWidth>(q) = ac;
    }

    // Schur complement elimination of all board poses.
    Eigen::MatrixXd H_schur = H;
    Eigen::VectorXd g_schur = a;
    std::vector<Eigen::LDLT<Eigen::Matrix<double, 6, 6>>> G_ldlt(n_frames);
    for (size_t f = 0; f < n_frames; ++f) {
      G[f].diagonal().array() += 1e-7;
      G_ldlt[f].compute(G[f]);
      const Eigen::MatrixXd G_inv_B = G_ldlt[f].solve(B[f]);
      const Eigen::Matrix<double, 6, 1> G_inv_b = G_ldlt[f].solve(b[f]);
      H_schur.noalias() -= B[f].transpose() * G_inv_B;
      g_schur.noalias() -= B[f].transpose() * G_inv_b;
    }

    const double damp = std::max(1e-8, 1e-3 * std::pow(0.5, step));
    for (int i = 0; i < total_cam_params; ++i) {
      H_schur(i, i) += H_schur(i, i) * damp;
    }

    const Eigen::VectorXd dx = -H_schur.ldlt().solve(g_schur);
    if (!dx.allFinite()) {
      spdlog::warn("board_calibration: non-finite update at step {}", step);
      break;
    }

    for (size_t f = 0; f < n_frames; ++f) {
      const Eigen::Matrix<double, 6, 1> db = -G_ldlt[f].solve(b[f] + B[f] * dx);
      board_rot[f] = so3_exp(db.head<3>()) * board_rot[f];
      board_center[f] += db.tail<3>();
    }

    for (size_t c = 0; c < num_cams; ++c) {
      const int q = static_cast<int>(c) * kCamWidth;
      rot[c] = so3_exp(dx.segment<3>(q)) * rot[c];
      t_mm[c] += dx.segment<3>(q + 3);
      lens[c] += dx.segment<8>(q + 6);
    }
  }

  // Convert cameras from BA Y-down mm into Stargazer Y-up metres via proper rotation diag(1,-1,-1).
  const Eigen::Matrix3d S = Eigen::Vector3d(1.0, -1.0, -1.0).asDiagonal();
  result.cameras.resize(num_cams);
  for (size_t c = 0; c < num_cams; ++c) {
    board_camera_result_t cr;
    cr.name = camera_names[c];
    cr.camera.width = static_cast<uint32_t>(config.image_width);
    cr.camera.height = static_cast<uint32_t>(config.image_height);
    cr.camera.intrin.fx = static_cast<float>(lens[c](0));
    cr.camera.intrin.fy = static_cast<float>(lens[c](0));
    cr.camera.intrin.cx = static_cast<float>(lens[c](1));
    cr.camera.intrin.cy = static_cast<float>(lens[c](2));
    cr.camera.intrin.coeffs = {static_cast<float>(lens[c](3)), static_cast<float>(lens[c](4)),
                               static_cast<float>(lens[c](5)), static_cast<float>(lens[c](6)),
                               0.0f};

    const Eigen::Matrix3d R_yup = rot[c] * S.transpose();
    const Eigen::Vector3d t_m = t_mm[c] * 0.001;
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        cr.camera.extrin.rotation[col][row] = static_cast<float>(R_yup(row, col));
      }
      cr.camera.extrin.translation[row] = static_cast<float>(t_m(row));
    }

    // Leave-one-camera-out validation on held-out frames.
    if (!val_obs.empty()) {
      std::vector<double> errors;
      for (size_t f = 0; f < val_obs.size(); ++f) {
        if (!val_valid[f][c]) continue;
        int count = 0;
        for (size_t k = 0; k < num_cams; ++k) {
          if (val_valid[f][k]) ++count;
        }
        if (count < 3) continue;

        auto obs_f = val_obs[f];
        auto valid_f = val_valid[f];
        for (size_t k = 0; k < num_cams; ++k) {
          if (valid_f[k]) {
            for (int p = 0; p < kBoardPoints; ++p) {
              obs_f[k][p] += val_vel[f][k][p] * lens[k](7);
            }
          }
        }
        valid_f[c] = false;
        std::vector<Eigen::Matrix3d> br;
        std::vector<Eigen::Vector3d> bc;
        triangulate_board_poses(board, rot, t_mm, lens, {obs_f}, {valid_f}, br, bc);

        for (int p = 0; p < kBoardPoints; ++p) {
          const Eigen::Vector3d world = br[0] * board[p] + bc[0];
          const auto pr = project_point(rot[c] * world + t_mm[c], lens[c]);
          errors.push_back((pr.uv - obs_f[c][p]).norm());
        }
        ++cr.held_out_frames;
      }
      if (!errors.empty()) {
        std::sort(errors.begin(), errors.end());
        cr.held_out_median_px = errors[errors.size() / 2];
        cr.held_out_p95_px = errors[errors.size() * 95 / 100];
      }
    }

    result.cameras[c] = std::move(cr);
  }

  result.converged = true;
  return result;
}

}  // namespace stargazer::calibration
