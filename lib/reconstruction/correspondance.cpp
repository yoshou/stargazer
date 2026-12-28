#include "correspondance.hpp"

#include <algorithm>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/graphviz.hpp>
#include <boost/graph/undirected_graph.hpp>
#include <cmath>
#include <map>
#include <opencv2/opencv.hpp>
#include <unordered_set>
#include <vector>

#include "parameters.hpp"
#include "triangulation.hpp"

namespace stargazer::reconstruction {
template <typename F>
static void dfs(const adj_list_t& adj, std::size_t v, std::vector<std::uint32_t>& visited, F pred) {
  visited[v] = 1;
  pred(v);

  for (auto u : adj[v]) {
    if (!visited[u]) {
      dfs(adj, u, visited, pred);
    }
  }
}

template <typename V, typename F>
static void dfs(const adj_list_t& adj, std::size_t v, std::vector<std::uint32_t>& visited, V visit,
                F pred) {
  if (!visit(v)) {
    return;
  }
  if (visited[v]) {
    return;
  }

  visited[v] = 1;
  pred(v);

  for (auto u : adj[v]) {
    dfs(adj, u, visited, visit, pred);
  }
}

void compute_observations(const adj_list_t& adj,
                          std::vector<std::vector<std::size_t>>& connected_graphs) {
  const auto n = adj.size();
  std::vector<std::uint32_t> visited(n, 0);

  connected_graphs.clear();
  for (std::size_t v = 0; v < n; v++) {
    if (!visited[v]) {
      std::vector<std::size_t> connected_nodes;

      dfs(adj, v, visited, [&](std::size_t u) { connected_nodes.push_back(u); });

      connected_graphs.push_back(connected_nodes);
    }
  }
}

bool has_soft_correspondance(const std::vector<node_t>& nodes, const node_index_list_t& graph) {
  std::unordered_set<size_t> groups;

  for (const auto v : graph) {
    const auto group = nodes[v].camera_idx;
    const auto [it, inserted] = groups.insert(group);
    if (!inserted) {
      return true;
    }
  }

  return false;
}

void remove_ambiguous_observations(const std::vector<node_t>& nodes, adj_list_t& adj,
                                   const std::vector<camera_t>& cameras, double world_thresh) {
  std::vector<std::vector<std::size_t>> connected_graphs;
  compute_observations(adj, connected_graphs);

  // Remove ambiguous edges
  // If there is a path between the points of inconsitency, there is a combination of edges
  // with a large 3D point distance from the 2D point pair in the edge connecting to a node.
  for (const auto& g : connected_graphs) {
    if (!has_soft_correspondance(nodes, g)) {
      continue;
    }

    std::vector<std::pair<std::size_t, std::size_t>> remove_edges;
    for (const auto v : g) {
      std::vector<std::pair<std::size_t, std::size_t>> edges;
      for (const auto u : adj[v]) {
        edges.push_back(std::make_pair(u, v));
      }

      std::vector<glm::vec3> markers;
      for (std::size_t i = 0; i < edges.size(); i++) {
        const auto get_camera_point = [&nodes, &cameras](const std::size_t v) {
          return std::make_pair(nodes[v].pt, cameras[nodes[v].camera_idx]);
        };

        {
          const auto [pt1, camera1] = get_camera_point(edges[i].first);
          const auto [pt2, camera2] = get_camera_point(edges[i].second);
          const auto marker = triangulate(pt1, pt2, camera1, camera2);
          markers.push_back(marker);
        }
      }

      for (std::size_t i = 0; i < edges.size(); i++) {
        for (std::size_t j = i + 1; j < edges.size(); j++) {
          const auto e1 = edges[i];
          const auto e2 = edges[j];

          const auto marker1 = markers[i];
          const auto marker2 = markers[j];

          if (glm::distance(marker1, marker2) > world_thresh) {
            remove_edges.push_back(e1);
            remove_edges.push_back(e2);
          }
        }
      }
    }

    for (const auto& e : remove_edges) {
      const auto u = e.first;
      const auto v = e.second;
      {
        auto iter =
            std::remove_if(adj[v].begin(), adj[v].end(), [u](const size_t u_) { return u == u_; });
        adj[v].erase(iter, adj[v].end());
      }
      {
        auto iter =
            std::remove_if(adj[u].begin(), adj[u].end(), [v](const size_t v_) { return v == v_; });
        adj[u].erase(iter, adj[u].end());
      }
    }
  }
}

void compute_hard_correspondance(const std::vector<node_t>& nodes, adj_list_t& adj) {
  std::vector<size_t> id(nodes.size(), -1);
  std::vector<std::unordered_set<size_t>> camera_list;

  const auto n = adj.size();
  std::vector<std::uint32_t> visited(n, 0);

  for (std::size_t v = 0; v < n; v++) {
    if (!visited[v]) {
      const auto i = camera_list.size();
      camera_list.push_back(std::unordered_set<size_t>());

      auto visit_func = [&, i](std::size_t u) {
        return camera_list[i].find(nodes[u].camera_idx) == camera_list[i].end();
      };

      auto visited_func = [&, i](std::size_t u) {
        id[u] = i;
        camera_list[i].insert(nodes[u].camera_idx);
      };

      dfs(adj, v, visited, visit_func, visited_func);
    }
  }

  adj_list_t new_adj(adj.size());
  for (std::size_t v = 0; v < adj.size(); v++) {
    for (std::size_t u : adj[v]) {
      assert(id[u] != static_cast<size_t>(-1));
      assert(id[v] != static_cast<size_t>(-1));
      if (id[u] == id[v]) {
        new_adj[v].push_back(u);
        new_adj[u].push_back(v);
      }
    }
  }

  adj = new_adj;
}

namespace {
struct ray_t {
  glm::dvec3 origin;
  glm::dvec3 direction;
  glm::vec2 pixel;
};

struct candidate_t {
  glm::dvec3 position;
  node_index_list_t observations;
  double error;
  size_t first, second;
};

// Choose at most one detection per camera in undistorted pixel space.
double collect(const glm::dvec3& position, const std::vector<camera_t>& cameras,
               const std::vector<ray_t>& rays, const std::vector<size_t>& offsets, double radius,
               node_index_list_t& indices) {
  indices.clear();
  double error = 0;
  for (size_t c = 0; c < cameras.size(); ++c) {
    const auto& camera = cameras[c];
    const auto p = camera.extrin.rotation * glm::vec3(position) + camera.extrin.translation;
    if (!(p.z > 0)) continue;
    const auto& k = camera.intrin;
    const glm::vec2 projection(k.fx * p.x / p.z + k.cx, k.fy * p.y / p.z + k.cy);
    float best = radius * radius;
    size_t nearest = rays.size();
    for (size_t i = offsets[c]; i < offsets[c + 1]; ++i) {
      const auto d = rays[i].pixel - projection;
      const auto squared = glm::dot(d, d);
      if (squared < best) {
        best = squared;
        nearest = i;
      }
    }
    if (nearest != rays.size()) {
      indices.push_back(nearest);
      error += best;
    }
  }
  return error;
}

// Minimize distance to each ray in the common calibration space. Limit
// the influence of observations with a large projected residual.
bool refine(glm::dvec3& position, const node_index_list_t& indices, const std::vector<ray_t>& rays,
            const std::vector<node_t>& nodes, const std::vector<camera_t>& cameras) {
  glm::dmat3 normal(0.0);
  glm::dvec3 rhs(0.0);
  for (auto i : indices) {
    const auto& ray = rays[i];
    const auto& camera = cameras[nodes[i].camera_idx];
    const auto p = camera.extrin.rotation * glm::vec3(position) + camera.extrin.translation;
    if (!(p.z > 0)) return false;
    const auto& k = camera.intrin;
    const auto scale = (k.fx + k.fy) / (2.0 * p.z);
    const auto projector = glm::dmat3(1.0) - glm::outerProduct(ray.direction, ray.direction);
    const auto residual = projector * (position - ray.origin) * scale;
    const auto weight = 1.0 / (1.0 + glm::dot(residual, residual) / 2.25);
    normal += weight * projector;
    rhs += weight * (projector * ray.origin);
  }
  if (!(glm::determinant(normal) > 0)) return false;
  position = glm::inverse(normal) * rhs;
  return std::isfinite(position.x) && std::isfinite(position.y) && std::isfinite(position.z);
}
}  // namespace

std::vector<marker_match_t> match_markers(const std::vector<std::vector<glm::vec2>>& pts,
                                          const std::vector<camera_t>& cameras,
                                          std::vector<node_t>& nodes, double screen_thresh) {
  nodes.clear();
  if (cameras.size() < 2 || cameras.size() != pts.size() || !(screen_thresh > 0)) return {};
  std::vector<ray_t> rays;
  std::vector<size_t> offsets{0};
  for (size_t c = 0; c < cameras.size(); ++c) {
    const auto& camera = cameras[c];
    const auto& k = camera.intrin;
    const auto rotation = glm::transpose(glm::dmat3(camera.extrin.rotation));
    const auto origin = -(rotation * glm::dvec3(camera.extrin.translation));
    std::vector<cv::Point2f> pixels;
    for (size_t i = 0; i < pts[c].size(); ++i) {
      const auto pt = pts[c][i];
      if (!(pt.x >= 0 && pt.y >= 0) || !std::isfinite(pt.x) || !std::isfinite(pt.y)) continue;
      pixels.emplace_back(pt.x, pt.y);
      nodes.push_back({pt, c, i});
    }
    if (!pixels.empty()) {
      cv::Mat intrinsic, distortion;
      get_cv_intrinsic(k, intrinsic, distortion);
      std::vector<cv::Point2f> normalized;
      cv::undistortPoints(pixels, normalized, intrinsic, distortion);
      for (const auto& p : normalized) {
        const auto direction = glm::normalize(rotation * glm::dvec3(p.x, p.y, 1));
        rays.push_back({origin, direction, {k.fx * p.x + k.cx, k.fy * p.y + k.cy}});
      }
    }
    offsets.push_back(rays.size());
  }

  const size_t minimum = std::min<size_t>(3, cameras.size());
  std::vector<candidate_t> candidates;
  node_index_list_t indices;
  // The closest points on two rays provide a seed. Near-parallel rays
  // have poor depth precision even if the cameras face different directions.
  constexpr double min_sine_squared = 0.0076;  // 5 degrees
  for (size_t i = 0; i < rays.size(); ++i) {
    const auto& a = rays[i];
    const auto& k = cameras[nodes[i].camera_idx].intrin;
    for (size_t c = nodes[i].camera_idx + 1; c < cameras.size(); ++c) {
      if (offsets[c] == offsets[c + 1]) continue;
      const auto delta = rays[offsets[c]].origin - a.origin;
      const auto plane = glm::cross(a.direction, delta);
      const auto& other = cameras[c].intrin;
      const double tolerance = screen_thresh * (1.0 / k.fx + 1.0 / other.fx);
      const double limit = glm::dot(plane, plane) * tolerance * tolerance;
      for (size_t j = offsets[c]; j < offsets[c + 1]; ++j) {
        const auto& b = rays[j];
        const double epipolar = glm::dot(plane, b.direction);
        if (epipolar * epipolar > limit) continue;
        const double cosine = glm::dot(a.direction, b.direction);
        const double denom = 1.0 - cosine * cosine;
        if (!(denom > min_sine_squared)) continue;
        const double u = glm::dot(a.direction, delta);
        const double v = glm::dot(b.direction, delta);
        const double da = (u - cosine * v) / denom;
        const double db = (cosine * u - v) / denom;
        if (da <= 0 || db <= 0) continue;
        const auto seed = (a.origin + da * a.direction + b.origin + db * b.direction) * 0.5;
        const double cost = collect(seed, cameras, rays, offsets, screen_thresh, indices);
        if (indices.size() < minimum || !std::binary_search(indices.begin(), indices.end(), i) ||
            !std::binary_search(indices.begin(), indices.end(), j))
          continue;
        candidates.push_back({seed, indices, cost, i, j});
      }
    }
  }

  std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
    if (a.observations.size() != b.observations.size())
      return a.observations.size() > b.observations.size();
    return a.error < b.error;
  });

  std::vector<marker_match_t> matches;
  std::vector<bool> claimed(nodes.size());
  for (const auto& candidate : candidates) {
    if (claimed[candidate.first] || claimed[candidate.second]) continue;
    auto position = candidate.position;
    indices = candidate.observations;
    // Occlusion in one image must not veto a separate set of valid rays.
    const auto unavailable = [&](size_t i) { return claimed[i]; };
    std::erase_if(indices, unavailable);
    if (indices.size() < minimum) continue;
    if (!refine(position, indices, rays, nodes, cameras)) continue;
    // After the seed has independent support, include less precise views
    // of the same marker before they can form a second, displaced estimate.
    collect(position, cameras, rays, offsets, screen_thresh * 1.5, indices);
    std::erase_if(indices, unavailable);
    if (indices.size() < minimum) continue;
    if (!refine(position, indices, rays, nodes, cameras)) continue;
    for (auto i : indices) claimed[i] = true;
    // Separate camera groups can each reconstruct the same highlight. Join
    // close estimates only when no camera has resolved two distinct spots.
    constexpr double merge_distance = 0.01;  // calibration space
    auto same_marker = [&](const marker_match_t& match) {
      const auto d = position - glm::dvec3(match.position);
      if (glm::dot(d, d) >= merge_distance * merge_distance) return false;
      for (auto i : indices) {
        for (auto j : match.observations) {
          if (nodes[i].camera_idx == nodes[j].camera_idx) return false;
        }
      }
      return true;
    };
    const auto previous = std::find_if(matches.begin(), matches.end(), same_marker);
    if (previous == matches.end()) {
      matches.push_back({glm::vec3(position), indices});
    } else {
      auto estimate = glm::dvec3(previous->position);
      auto& support = previous->observations;
      support.insert(support.end(), indices.begin(), indices.end());
      if (refine(estimate, support, rays, nodes, cameras)) previous->position = estimate;
    }
  }
  return matches;
}

void find_correspondance(const std::vector<std::vector<glm::vec2>>& pts,
                         const std::vector<camera_t>& cameras, std::vector<node_t>& nodes,
                         adj_list_t& adj, double screen_thresh) {
  const auto matches = match_markers(pts, cameras, nodes, screen_thresh);
  adj.assign(nodes.size(), {});
  for (const auto& match : matches) {
    for (auto i : match.observations) {
      for (auto j : match.observations) {
        if (i != j) adj[i].push_back(j);
      }
    }
  }
}

template <class Name>
class label_writer {
 public:
  label_writer(Name _name) : name(_name) {}
  template <class VertexOrEdge>
  void operator()(std::ostream& out, const VertexOrEdge& v) const {
    out << "[label=\"" << name.at(v) << "\"]";
  }

 private:
  Name name;
};

void save_graphs(const std::vector<node_t>& nodes, const adj_list_t& adj,
                 const std::string& prefix) {
  std::vector<node_index_list_t> connected_graphs;
  compute_observations(adj, connected_graphs);

  std::size_t count = 0;
  for (std::size_t i = 0; i < connected_graphs.size(); i++) {
    const auto& connected_graph = connected_graphs[i];
    if (connected_graph.size() < 2) {
      continue;
    }

    using graph_t = boost::adjacency_list<boost::setS, boost::vecS, boost::undirectedS>;
    graph_t g;

    std::map<graph_t::vertex_descriptor, std::string> labels;

    std::map<std::size_t, graph_t::vertex_descriptor> g_nodes;
    for (const auto v : connected_graph) {
      const auto node = boost::add_vertex(g);
      g_nodes.insert(std::make_pair(v, node));
      const auto c = nodes[v].camera_idx;
      const auto i = nodes[v].point_idx;
      labels[node] = std::to_string(c) + "," + std::to_string(i);
    }

    for (const auto v : connected_graph) {
      for (const auto u : adj[v]) {
        boost::add_edge(g_nodes[u], g_nodes[v], g);
      }
    }

    std::ofstream file(prefix + std::to_string(count++) + ".dot");
    boost::write_graphviz(file, g, label_writer<decltype(labels)>(labels));
  }
}
}  // namespace stargazer::reconstruction
