#include "reconstruction.hpp"

#include <vector>

#include "correspondance.hpp"
#include "parameters.hpp"
#include "point_data.hpp"
namespace stargazer::reconstruction {
std::vector<glm::vec3> reconstruct(const std::vector<stargazer::camera_t>& camera_list,
                                   const std::vector<std::vector<glm::vec2>>& camera_pts,
                                   glm::mat4 axis) {
  std::vector<node_t> nodes;
  constexpr double reprojection_radius_px = 1.5;
  const auto matches = match_markers(camera_pts, camera_list, nodes, reprojection_radius_px);
  std::vector<glm::vec3> markers;
  markers.reserve(matches.size());
  for (const auto& match : matches) {
    markers.emplace_back(axis * glm::vec4(match.position, 1.0f));
  }
  return markers;
}

std::vector<glm::vec3> reconstruct(
    const std::map<std::string, stargazer::camera_t>& cameras,
    const std::map<std::string, std::vector<stargazer::point_data>>& frame, glm::mat4 axis) {
  std::vector<std::vector<glm::vec2>> camera_pts;
  std::vector<stargazer::camera_t> camera_list;
  for (const auto& [camera_name, camera] : cameras) {
    std::vector<glm::vec2> pts;
    for (const auto& pt : frame.at(camera_name)) {
      pts.push_back(pt.point);
    }
    camera_pts.push_back(pts);
    camera_list.push_back(camera);
  }
  return reconstruct(camera_list, camera_pts, axis);
}
}  // namespace stargazer::reconstruction
