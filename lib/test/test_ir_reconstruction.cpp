#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <vector>

#include "coalsack/ext/blob_detector.h"
#include "correspondance.hpp"
#include "reconstruction.hpp"
#include "utils.hpp"

namespace {
using namespace stargazer;
using namespace stargazer::reconstruction;

TEST(IrMarkers, LocatesSmallHighlightsBetweenPixelsWithPaddedRows) {
  constexpr int width = 48, height = 32, stride = 64;
  std::vector<uint8_t> pixels(stride * height, 255);
  const glm::vec2 center(17.34f, 12.79f);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      const auto d = glm::vec2(x, y) - center;
      pixels[y * stride + x] = std::lround(20 + 210 * std::exp(-glm::dot(d, d) / 4.5f));
    }
  }
  pixels[20 * stride + 36] = 255;
  coalsack::blob_detector detector(pixels.data(), width, height, stride);
  detector.min_area = 3;
  detector.min_circularity = 0.55;
  detector.min_threshold = 60;
  detector.max_threshold = 140;
  detector.step_threshold = 25;
  std::vector<coalsack::circle_t> blobs;
  detector.detect(blobs);
  ASSERT_EQ(blobs.size(), 1u);
  EXPECT_NEAR(blobs[0].p.x, center.x, 0.08);
  EXPECT_NEAR(blobs[0].p.y, center.y, 0.08);
}

camera_t camera_at(float x, float y) {
  camera_t cam{};
  cam.width = 640;
  cam.height = 480;
  cam.intrin = {600, 600, 320, 240, {0.1f, -0.02f, 0.001f, 0, 0}};
  cam.extrin.rotation = glm::mat3(1);
  cam.extrin.translation = {-x, -y, 0};
  return cam;
}

TEST(IrMarkers, PreservesTwoDepthsWhenOneCameraSeesOverlappingMarkers) {
  const std::vector<camera_t> cameras{camera_at(0, 0), camera_at(-0.7f, 0), camera_at(0.7f, 0),
                                      camera_at(0, 0.6f), camera_at(0, -0.6f)};
  const glm::vec3 near(0, 0, 2), far(0, 0, 2.25f);
  std::vector<std::vector<glm::vec2>> points;
  for (auto& camera : cameras) {
    points.push_back({project(camera, near), project(camera, far)});
  }
  points[0].pop_back();
  points[2].push_back({360, 305});
  points[3].push_back({std::numeric_limits<float>::quiet_NaN(), 0});
  std::vector<node_t> nodes;
  const auto matches = match_markers(points, cameras, nodes, 1.5);
  ASSERT_EQ(matches.size(), 2u);
  std::set<size_t> used;
  for (const auto& match : matches) {
    std::set<size_t> views;
    for (auto i : match.observations) {
      EXPECT_TRUE(used.insert(i).second);
      EXPECT_TRUE(views.insert(nodes.at(i).camera_idx).second);
    }
    EXPECT_GE(views.size(), 4u);
  }
  std::reverse(points.begin(), points.end());
  std::vector<camera_t> reversed(cameras.rbegin(), cameras.rend());
  auto markers = reconstruct(reversed, points);
  ASSERT_EQ(markers.size(), 2u);
  if (markers[0].z > markers[1].z) std::swap(markers[0], markers[1]);
  EXPECT_LT(glm::distance(markers[0], near), 0.001f);
  EXPECT_LT(glm::distance(markers[1], far), 0.001f);
}

TEST(IrMarkers, JoinsSplitEstimatesButKeepsIndividuallyResolvedSpots) {
  const std::vector<camera_t> cameras{camera_at(-0.4f, 0),   camera_at(0.4f, 0),
                                      camera_at(0, 0.3f),    camera_at(0, -0.3f),
                                      camera_at(0.4f, 0.3f), camera_at(-0.4f, -0.3f)};
  const glm::vec3 a(0, 0, 1), b(0.008f, 0, 1);
  std::vector<std::vector<glm::vec2>> points;
  for (size_t i = 0; i < cameras.size(); ++i) {
    points.push_back({project(cameras[i], i < 3 ? a : b)});
    ASSERT_GE(points.back().front().x, 0.f);
    ASSERT_GE(points.back().front().y, 0.f);
  }
  auto markers = reconstruct(cameras, points);
  ASSERT_EQ(markers.size(), 1u);
  EXPECT_LT(glm::distance(markers.front(), (a + b) * 0.5f), 0.006f);
  for (size_t i = 0; i < cameras.size(); ++i) {
    points[i] = {project(cameras[i], a), project(cameras[i], b)};
  }
  EXPECT_EQ(reconstruct(cameras, points).size(), 2u);
}

TEST(IrMarkers, RejectsParallelRaysAndBehindCameraIntersections) {
  const auto left = camera_at(-0.4f, 0);
  const auto right = camera_at(0.4f, 0);
  EXPECT_TRUE(reconstruct({left, right}, {{{320, 240}}, {{320, 240}}}).empty());
  EXPECT_TRUE(reconstruct({left, right}, {{{220, 240}}, {{420, 240}}}).empty());
  EXPECT_TRUE(reconstruct({left, right}, {{{320, 240}}}).empty());
  const glm::vec3 target(0.04f, 0.1f, 2);
  const auto points =
      reconstruct({left, right}, {{project(left, target)}, {project(right, target)}});
  ASSERT_EQ(points.size(), 1u);
  EXPECT_LT(glm::distance(points[0], target), 0.001f);
}
}  // namespace
