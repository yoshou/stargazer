/// @file test_pose_primitives.cpp
/// @brief Unit and parity tests for stateless multi-view pose primitives, MLPs, and MIGraphX
/// inference.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "associator.hpp"
#include "body_bias_mlp.hpp"
#include "hand_denoise_mlp.hpp"
#include "multiview_association.hpp"
#include "mvpose.hpp"
#include "pose_types.hpp"
#include "robust_triangulation.hpp"
#include "rtm_inference.hpp"

namespace {

using namespace stargazer::mvpose;

constexpr association_config_t kWithAppearance{.enable_appearance_association = true};

camera_model_t make_synthetic_camera(const Eigen::Vector3d& pos, const Eigen::Vector3d& look_at,
                                     double fx = 1400.0, int w = 1920, int h = 1080) {
  const Eigen::Vector3d z_axis = (look_at - pos).normalized();
  const Eigen::Vector3d world_up(0.0, 1.0, 0.0);
  const Eigen::Vector3d x_axis = z_axis.cross(world_up).normalized();
  const Eigen::Vector3d y_axis = z_axis.cross(x_axis).normalized();  // OpenCV +Y down

  stargazer::camera_t cam{};
  cam.width = static_cast<uint32_t>(w);
  cam.height = static_cast<uint32_t>(h);
  cam.intrin.fx = static_cast<float>(fx);
  cam.intrin.fy = static_cast<float>(fx);
  cam.intrin.cx = static_cast<float>(w) * 0.5f;
  cam.intrin.cy = static_cast<float>(h) * 0.5f;
  cam.intrin.coeffs = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  Eigen::Matrix3d R;
  R.row(0) = x_axis.transpose();
  R.row(1) = y_axis.transpose();
  R.row(2) = z_axis.transpose();
  const Eigen::Vector3d t = -R * pos;

  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      cam.extrin.rotation[col][row] = static_cast<float>(R(row, col));
    }
    cam.extrin.translation[row] = static_cast<float>(t(row));
  }
  return camera_model_t::from_camera_t(cam);
}

std::vector<camera_model_t> make_five_camera_ring() {
  std::vector<camera_model_t> cams;
  const Eigen::Vector3d target(0.0, 0.9, 0.0);
  for (int i = 0; i < 5; ++i) {
    const double theta = (2.0 * M_PI * i) / 5.0;
    const Eigen::Vector3d pos(2.5 * std::cos(theta), 1.6, 2.5 * std::sin(theta));
    cams.push_back(make_synthetic_camera(pos, target));
  }
  return cams;
}

TEST(PosePrimitivesTest, RobustTriangulationRejectsOutlierView) {
  const auto cams = make_five_camera_ring();
  const Eigen::Vector3d gt(0.25, 1.05, -0.35);

  std::vector<Eigen::Vector2d> uv(5);
  std::vector<double> scores(5, 0.9);
  for (int v = 0; v < 5; ++v) {
    uv[v] = cams[v].project(gt);
  }
  // Inject a gross 120 px outlier in camera 2.
  uv[2] += Eigen::Vector2d(120.0, -85.0);

  const auto res = triangulate_point(cams, uv, scores);
  ASSERT_TRUE(res.valid);
  EXPECT_EQ(res.inlier_views, 4u);
  EXPECT_LT((res.position - gt).norm(), 3e-3);
}

TEST(PosePrimitivesTest, RobustTriangulationInvalidatesSingleView) {
  const auto cams = make_five_camera_ring();
  const Eigen::Vector3d gt(0.0, 1.0, 0.0);

  std::vector<Eigen::Vector2d> uv(5);
  std::vector<double> scores = {0.9, 0.1, 0.05, 0.0, 0.15};
  for (int v = 0; v < 5; ++v) {
    uv[v] = cams[v].project(gt);
  }
  const auto res = triangulate_point(cams, uv, scores);
  EXPECT_FALSE(res.valid);
}

TEST(PosePrimitivesTest, SingleFrameAssociationFindsTwoPeople) {
  const auto cams = make_five_camera_ring();
  const Eigen::Vector3d p0(-0.6, 0.95, 0.2);
  const Eigen::Vector3d p1(0.7, 0.85, -0.3);

  std::vector<std::vector<view_pose2d_t>> dets(5);
  for (int v = 0; v < 5; ++v) {
    // Deliberately reverse detection order in odd views to verify view-permutation invariance.
    const std::array<Eigen::Vector3d, 2> order =
        (v % 2 == 0) ? std::array{p0, p1} : std::array{p1, p0};
    for (const auto& center : order) {
      view_pose2d_t pose;
      pose.keypoints.fill(Eigen::Vector2d(0.0, 0.0));
      pose.scores.fill(0.0);
      pose.keypoints[11] = cams[v].project(center + Eigen::Vector3d(-0.08, 0.0, 0.0));
      pose.keypoints[12] = cams[v].project(center + Eigen::Vector3d(0.08, 0.0, 0.0));
      pose.scores[11] = 0.92;
      pose.scores[12] = 0.90;
      dets[v].push_back(pose);
    }
  }

  int calls = 0;
  const auto people = associate_single_frame(cams, dets, kWithAppearance, [&] {
    ++calls;
    return Eigen::MatrixXf();
  });
  EXPECT_EQ(calls, 0);
  ASSERT_EQ(people.size(), 2u);

  for (const auto& target : {p0, p1}) {
    double best_err = 1e9;
    for (const auto& person : people) {
      best_err = std::min(best_err, (person.pelvis_center - target).norm());
    }
    EXPECT_LT(best_err, 0.02);
  }
}

TEST(PosePrimitivesTest, DuplicateBoxesAloneDoNotTriggerAppearance) {
  const auto cams = make_five_camera_ring();
  std::vector<std::vector<view_pose2d_t>> dets(cams.size());
  for (size_t v = 0; v < cams.size(); ++v) {
    for (double x : {-0.7, 0.7}) {
      view_pose2d_t pose;
      pose.keypoints[11] = pose.keypoints[12] = cams[v].project(Eigen::Vector3d(x, 0.9, 0));
      pose.scores[11] = pose.scores[12] = 0.95;
      dets[v].push_back(pose);
    }
  }
  dets[2].push_back(dets[2].front());
  int queries = 0;
  const auto people = associate_single_frame(cams, dets, kWithAppearance, [&] {
    ++queries;
    return Eigen::MatrixXf();
  });
  EXPECT_EQ(people.size(), 2u);
  EXPECT_EQ(queries, 0);
}

TEST(PosePrimitivesTest, CamStyleAffinityUsesFullDistanceMatrixAndSampleStdDev) {
  Eigen::MatrixXf f(2, 3);
  f << 1, 1, 0, 0, 0, 1;
  const auto a = pairwise_affinity(f);
  ASSERT_EQ(a.rows(), 3);
  ASSERT_EQ(a.cols(), 3);
  // Five zero distances and four squared distances of two.
  auto expected = [](double d) {
    return 1 / (1 + std::exp(5 * (d - 8. / 9.) / std::sqrt(10. / 9.)));
  };
  EXPECT_NEAR(a(0, 1), expected(0), 1e-6);
  EXPECT_NEAR(a(0, 2), expected(2), 1e-6);
  EXPECT_EQ(a(0, 2), a(2, 0));
  EXPECT_EQ(pairwise_affinity(Eigen::MatrixXf::Constant(2048, 3, 0.1f)).size(), 0);
  f(0, 0) = NAN;
  EXPECT_EQ(pairwise_affinity(f).size(), 0);
}

class AmbiguousViewTest : public testing::Test {
 protected:
  const std::vector<camera_model_t> cams = make_five_camera_ring();
  const Eigen::Vector3d target{0, 0.9, 0};
  const Eigen::Vector3d axis = (target - cams[0].center).normalized();
  const std::array<Eigen::Vector3d, 2> centers{target - 0.45 * axis, target + 0.45 * axis};
  std::vector<std::vector<view_pose2d_t>> dets;

  void SetUp() override {
    // The projections coincide in view 0. Other views separate the two people.
    dets.resize(cams.size());
    for (size_t v = 0; v < cams.size(); ++v) {
      for (const auto& center : centers) {
        view_pose2d_t pose;
        pose.keypoints[11] = pose.keypoints[12] = cams[v].project(center);
        pose.scores[11] = pose.scores[12] = 0.95;
        dets[v].push_back(pose);
      }
    }
  }
};

TEST_F(AmbiguousViewTest, DefaultUsesGeometryEvenWithAnAppearanceProvider) {
  EXPECT_FALSE(association_config_t{}.enable_appearance_association);
  const auto plain = associate_single_frame(cams, dets);
  ASSERT_EQ(plain.size(), 2u);
  const auto disabled = associate_single_frame(cams, dets, {}, [] {
    ADD_FAILURE() << "Appearance inference must be opt-in";
    return Eigen::MatrixXf();
  });
  ASSERT_EQ(disabled.size(), plain.size());
  for (size_t i = 0; i < plain.size(); ++i) {
    EXPECT_EQ(disabled[i].view_detection_ids, plain[i].view_detection_ids);
    EXPECT_EQ(disabled[i].pelvis_center, plain[i].pelvis_center);
  }
}

TEST_F(AmbiguousViewTest, EnabledUsesReferencesFromOtherViews) {
  for (int reverse : {0, 1}) {
    int calls = 0;
    auto identity = [reverse](int i) { return (i % 2) ^ (i < 2 ? reverse : 0); };
    auto matches = associate_single_frame(cams, dets, kWithAppearance, [&] {
      ++calls;
      Eigen::MatrixXf a(10, 10);
      for (int i = 0; i < 10; ++i)
        for (int j = 0; j < 10; ++j) a(i, j) = identity(i) == identity(j) ? 1.f : 0.0001f;
      return a;
    });
    EXPECT_EQ(calls, 1);
    ASSERT_EQ(matches.size(), 2u);
    for (const auto& m : matches) {
      int p = (m.pelvis_center - centers[0]).norm() < 0.02 ? 0 : 1;
      EXPECT_LT((m.pelvis_center - centers[p]).norm(), 0.02);
      for (size_t v = 0; v < cams.size(); ++v)
        EXPECT_EQ(m.view_detection_ids[v], identity(2 * v + p));
    }
  }
}

TEST_F(AmbiguousViewTest, MissingFeaturesPreserveGeometry) {
  const auto plain = associate_single_frame(cams, dets);
  const auto missing =
      associate_single_frame(cams, dets, kWithAppearance, [] { return Eigen::MatrixXf(); });
  ASSERT_EQ(missing.size(), plain.size());
  for (size_t i = 0; i < plain.size(); ++i)
    EXPECT_EQ(missing[i].view_detection_ids, plain[i].view_detection_ids);
}

TEST_F(AmbiguousViewTest, SinglePersonDoesNotTriggerAppearance) {
  for (auto& view : dets) view.resize(1);
  int calls = 0;
  auto single = associate_single_frame(cams, dets, kWithAppearance, [&] {
    ++calls;
    return Eigen::MatrixXf();
  });
  EXPECT_EQ(single.size(), 1u);
  EXPECT_EQ(calls, 0);
}

TEST(PosePrimitivesTest, AssociatorPreservesOrderingAcrossBatchBoundary) {
  const std::string models = std::string(STARGAZER_SOURCE_DIR) + "/models/mvpose";
  if (!std::filesystem::is_regular_file(models + "/associator.onnx"))
    GTEST_SKIP() << "Missing associator.onnx";
  associator model(models);
  std::vector<cv::Mat> crops;
  for (int i = 0; i < 6; ++i)
    crops.emplace_back(90 + i, 50 + i, CV_8UC3, cv::Scalar(40 * i, 255 - 26 * i, 80 + 9 * i));
  crops.push_back(crops.front());
  const auto a = model.affinity(crops);
  ASSERT_EQ(a.rows(), 7);
  ASSERT_EQ(a.cols(), 7);
  EXPECT_TRUE(a.allFinite());
  EXPECT_NEAR(a(0, 6), a(0, 0), 1e-5);
  EXPECT_GT(a(0, 6), a(0, 5));
  if (const auto* dir = std::getenv("STARGAZER_ASSOCIATOR_GPU_DIR")) {
    associator gpu(dir);
    const auto b = gpu.affinity(crops);
    ASSERT_EQ(b.rows(), 7);
    ASSERT_EQ(b.cols(), 7);
    EXPECT_LT((a - b).cwiseAbs().maxCoeff(), 0.02);
  }
  crops[1].release();
  EXPECT_EQ(model.affinity(crops).size(), 0);
}

TEST(PosePrimitivesTest, ExtrapolateMissingLimbYupMeters) {
  std::vector<triangulated_point_t> raw(kNumBodyJoints);
  auto set_pt = [&](int j, const Eigen::Vector3d& p) {
    raw[j].position = p;
    raw[j].valid = true;
    raw[j].inlier_views = 5;
    raw[j].confidence = 0.9f;
  };
  // Left side: shoulder(0), elbow(1), wrist(2), hip(3), knee(4), ankle(5)
  set_pt(0, {-0.2, 1.4, 0.0});
  set_pt(1, {-0.25, 1.1, 0.0});
  set_pt(2, {-0.25, 0.85, 0.0});
  set_pt(3, {-0.1, 0.95, 0.0});
  set_pt(4, {-0.1, 0.5, 0.0});
  set_pt(5, {-0.1, 0.08, 0.0});
  // Right side: shoulder(6), hip(9) present; elbow(7), wrist(8), knee(10), ankle(11) missing.
  set_pt(6, {0.2, 1.4, 0.0});
  set_pt(9, {0.1, 0.95, 0.0});

  std::array<Eigen::Vector3d, kNumBodyJoints> filled;
  ASSERT_TRUE(body_bias_mlp::extrapolate_missing_body_joints(raw, filled));
  EXPECT_NEAR(filled[7].y(), 1.1, 1e-6);
  EXPECT_NEAR(filled[8].y(), 0.85, 1e-6);
  EXPECT_NEAR(filled[10].y(), 0.5, 1e-6);
  EXPECT_NEAR(filled[11].y(), 0.08, 1e-6);
}

TEST(PosePrimitivesTest, LoadExportedMlpWeights) {
  const std::string body_path =
      std::string(STARGAZER_SOURCE_DIR) + "/models/mvpose/body_offsets_mlp.bin";
  const std::string hand_path =
      std::string(STARGAZER_SOURCE_DIR) + "/models/mvpose/hand_denoise_mlp.bin";
  if (!std::filesystem::exists(body_path) || !std::filesystem::exists(hand_path)) {
    GTEST_SKIP() << "Exported MLP binaries not present";
  }

  body_bias_mlp body_mlp;
  hand_denoise_mlp hand_mlp;
  EXPECT_TRUE(body_mlp.load(body_path));
  EXPECT_TRUE(hand_mlp.load(hand_path));
}

TEST(PosePrimitivesTest, ParityAgainstPythonReference) {
  const char* ref_env = std::getenv("STARGAZER_PARITY_REF_DIR");
  if (!ref_env || ref_env[0] == '\0') {
    GTEST_SKIP() << "Set STARGAZER_PARITY_REF_DIR to run optional Python parity reference test";
  }
  const std::filesystem::path ref_dir(ref_env);
  const auto ref_json_path = ref_dir / "reference.json";
  if (!std::filesystem::exists(ref_json_path)) {
    GTEST_SKIP() << "Optional Python parity reference not found at " << ref_json_path.string();
  }

  std::ifstream ifs(ref_json_path);
  const auto ref = nlohmann::json::parse(ifs);

  std::vector<camera_model_t> cams(5);
  std::vector<stargazer::camera_t> sg_cams(5);
  std::vector<cv::Mat> imgs(5);

  for (int v = 0; v < 5; ++v) {
    const auto& c = ref["cameras"][v];
    sg_cams[v].width = c["width"].get<uint32_t>();
    sg_cams[v].height = c["height"].get<uint32_t>();
    sg_cams[v].intrin.fx = static_cast<float>(c["K"][0][0].get<double>());
    sg_cams[v].intrin.fy = static_cast<float>(c["K"][1][1].get<double>());
    sg_cams[v].intrin.cx = static_cast<float>(c["K"][0][2].get<double>());
    sg_cams[v].intrin.cy = static_cast<float>(c["K"][1][2].get<double>());
    for (int k = 0; k < 5; ++k) {
      sg_cams[v].intrin.coeffs[k] = static_cast<float>(c["dist"][k].get<double>());
    }
    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        sg_cams[v].extrin.rotation[col][row] = static_cast<float>(c["R"][row][col].get<double>());
      }
      sg_cams[v].extrin.translation[row] = static_cast<float>(c["t"][row].get<double>());
    }
    cams[v] = camera_model_t::from_camera_t(sg_cams[v]);
    imgs[v] = cv::imread((ref_dir / ("view_" + std::to_string(v) + ".bmp")).string());
    ASSERT_FALSE(imgs[v].empty());
  }

  // 1. Exact numerical parity of triangulation, body_bias_mlp, self_occlusion, relative_weights,
  //    and hand_denoise_mlp given identical undistorted 2D inputs.
  std::vector<std::vector<view_pose2d_t>> dets(5);
  for (int v = 0; v < 5; ++v) {
    view_pose2d_t d;
    for (int j = 0; j < kNumCocoWholeBody; ++j) {
      d.keypoints[j] = Eigen::Vector2d(ref["pts_undist_540"][v][j][0].get<double>(),
                                       ref["pts_undist_540"][v][j][1].get<double>());
      d.scores[j] = ref["pts_undist_540"][v][j][2].get<double>();
    }
    dets[v].push_back(d);
  }

  rtm_config_t cfg;
  cfg.model_dir = std::string(STARGAZER_SOURCE_DIR) + "/models/mvpose";
  cfg.body_offsets_path = cfg.model_dir + "/body_offsets_mlp.bin";
  cfg.hand_denoise_path = cfg.model_dir + "/hand_denoise_mlp.bin";
  cfg.undistort_crops = false;  // First compare exact distorted-crop RTMPose parity vs Python.

  mvpose estimator(cfg);
  const auto recon = estimator.reconstruct_from_detections(cams, dets);
  ASSERT_EQ(recon.persons.size(), 1u);
  const auto& person = recon.persons[0];
  EXPECT_TRUE(person.body_bias_applied);

  double max_body_uv_err = 0.0;
  double max_score_err = 0.0;
  for (const auto& src : person.sources) {
    const int v = static_cast<int>(src.camera_index);
    for (int j = 0; j < kNumBodyJoints; ++j) {
      const double u_ref = ref["corrected_body_uv_540"][v][j][0].get<double>();
      const double v_ref = ref["corrected_body_uv_540"][v][j][1].get<double>();
      const double s_ref = ref["rel_body_scores"][v][j].get<double>();
      max_body_uv_err =
          std::max(max_body_uv_err, std::hypot(src.corrected_body_uvs[3 * j] - u_ref,
                                               src.corrected_body_uvs[3 * j + 1] - v_ref));
      max_score_err = std::max(max_score_err, std::abs(src.corrected_body_uvs[3 * j + 2] - s_ref));
    }
  }
  EXPECT_LT(max_body_uv_err, 5e-3) << "Max corrected 2D body UV delta (px): " << max_body_uv_err;
  EXPECT_LT(max_score_err, 1e-4) << "Max rel body score delta: " << max_score_err;

  double max_body_3d_mm = 0.0;
  for (int j = 0; j < kNumBodyJoints; ++j) {
    const int active_idx = wholebody_to_active65(kBodyRtmIndices[j]);
    const Eigen::Vector3d pt_ref(ref["final_body_yup_m"][j][0].get<double>(),
                                 ref["final_body_yup_m"][j][1].get<double>(),
                                 ref["final_body_yup_m"][j][2].get<double>());
    const Eigen::Vector3d pt_cpp = person.keypoints_xyz[active_idx].cast<double>();
    max_body_3d_mm = std::max(max_body_3d_mm, (pt_cpp - pt_ref).norm() * 1000.0);
  }
  EXPECT_LT(max_body_3d_mm, 0.2) << "Max body 3D delta (mm): " << max_body_3d_mm;

  double max_hand_3d_mm = 0.0;
  double max_bend_deg = 0.0;
  double max_hand_conf = 0.0;
  for (int side = 0; side < 2; ++side) {
    const auto& h = (side == 0) ? person.left_hand : person.right_hand;
    for (int k = 0; k < kNumHandLandmarks; ++k) {
      const Eigen::Vector3d pt_ref(ref["hand_landmarks_yup_m"][side][k][0].get<double>(),
                                   ref["hand_landmarks_yup_m"][side][k][1].get<double>(),
                                   ref["hand_landmarks_yup_m"][side][k][2].get<double>());
      max_hand_3d_mm =
          std::max(max_hand_3d_mm, (h.landmarks[k].cast<double>() - pt_ref).norm() * 1000.0);
    }
    for (int d = 0; d < kNumHandDigits; ++d) {
      max_hand_conf =
          std::max(max_hand_conf,
                   std::abs(h.digit_confidence[d] - ref["hand_confidence"][side][d].get<double>()));
      for (int b = 0; b < 2; ++b) {
        max_bend_deg = std::max(
            max_bend_deg,
            std::abs(h.flexion_deg[d * 2 + b] - ref["hand_bend_deg"][side][d][b].get<double>()));
      }
    }
  }
  EXPECT_LT(max_hand_3d_mm, 0.2) << "Max hand 3D delta (mm): " << max_hand_3d_mm;
  EXPECT_LT(max_bend_deg, 0.05) << "Max hand bend delta (deg): " << max_bend_deg;
  EXPECT_LT(max_hand_conf, 1e-4) << "Max hand conf delta: " << max_hand_conf;

  // 2. MIGraphX GPU RTMDet + RTMPose accuracy parity vs Python detector.py.
  auto backend = create_rtm_inference_backend(cfg);
  const auto det_boxes = backend->detect(imgs);
  double max_box_err_px = 0.0;
  for (int v = 0; v < 5; ++v) {
    ASSERT_GE(det_boxes[v].size(), 1u) << "No person detected in view " << v;
    const auto& b_ref = ref["det_boxes_540"][v][0];
    const auto& b_cpp = det_boxes[v][0];
    max_box_err_px = std::max(max_box_err_px, std::abs(b_cpp.left - b_ref[0].get<double>()));
    max_box_err_px = std::max(max_box_err_px, std::abs(b_cpp.top - b_ref[1].get<double>()));
    max_box_err_px = std::max(max_box_err_px, std::abs(b_cpp.right - b_ref[2].get<double>()));
    max_box_err_px = std::max(max_box_err_px, std::abs(b_cpp.bottom - b_ref[3].get<double>()));
  }
  std::cout << "[PARITY] RTMDet max box delta (540p px): " << max_box_err_px << std::endl;
  EXPECT_LT(max_box_err_px, 4.0);

  // Feed identical Python ROIs to RTMPose MIGraphX (undistort_crops=false) to isolate RTMPose
  // FP16-backbone + FP32-head numerical parity.
  std::vector<pose_crop_request_t> reqs(5);
  for (int v = 0; v < 5; ++v) {
    reqs[v].view_index = static_cast<size_t>(v);
    reqs[v].roi_cx = static_cast<float>(ref["regions_540"][v][0].get<double>());
    reqs[v].roi_cy = static_cast<float>(ref["regions_540"][v][1].get<double>());
    reqs[v].roi_scale = static_cast<float>(ref["regions_540"][v][2].get<double>());
  }
  const auto preds = backend->predict_poses(imgs, cams, reqs);
  ASSERT_EQ(preds.size(), 5u);

  double max_body_kp_crop_err = 0.0;
  double max_confident_body_err = 0.0;
  double mean_all_kp_crop_err = 0.0;
  std::vector<double> all_errs;
  for (int v = 0; v < 5; ++v) {
    for (int j = 0; j < kNumCocoWholeBody; ++j) {
      const double x_ref_crop = ref["pose_merged_crop"][v][j][0].get<double>();
      const double y_ref_crop = ref["pose_merged_crop"][v][j][1].get<double>();
      const double s_ref = ref["pose_merged_crop"][v][j][2].get<double>();
      const double x_cpp_crop =
          (preds[v].keypoints[j].x - reqs[v].roi_cx) / reqs[v].roi_scale + 144.0;
      const double y_cpp_crop =
          (preds[v].keypoints[j].y - reqs[v].roi_cy) / reqs[v].roi_scale + 192.0;
      const double err = std::hypot(x_cpp_crop - x_ref_crop, y_cpp_crop - y_ref_crop);
      mean_all_kp_crop_err += err;
      all_errs.push_back(err);
      if (std::find(kBodyRtmIndices.begin(), kBodyRtmIndices.end(), j) != kBodyRtmIndices.end()) {
        max_body_kp_crop_err = std::max(max_body_kp_crop_err, err);
        if (s_ref > 0.35) {
          max_confident_body_err = std::max(max_confident_body_err, err);
        }
        if (err > 0.5) {
          std::cout << "  [BODY DELTA > 0.5px] view=" << v << " j=" << j << " err=" << err
                    << " ref_score=" << s_ref << " cpp_score=" << preds[v].scores[j] << std::endl;
        }
      }
    }
  }
  std::sort(all_errs.begin(), all_errs.end());
  mean_all_kp_crop_err /= std::max<size_t>(1, all_errs.size());
  const double p95_err = all_errs[all_errs.size() * 95 / 100];
  std::cout << "[PARITY] RTMPose mean all-133 crop delta (px): " << mean_all_kp_crop_err
            << ", p95 (px): " << p95_err << ", max confident body (px): " << max_confident_body_err
            << ", max any body (px): " << max_body_kp_crop_err << std::endl;
  std::cout << "[PARITY] Body MLP max 2D delta (px): " << max_body_uv_err
            << ", Body 3D delta (mm): " << max_body_3d_mm
            << ", Hand 3D delta (mm): " << max_hand_3d_mm
            << ", Hand bend delta (deg): " << max_bend_deg << std::endl;
  EXPECT_LT(mean_all_kp_crop_err, 0.25);
  EXPECT_LT(p95_err, 0.55);
  EXPECT_LT(max_confident_body_err, 2.0);
}

}  // namespace
