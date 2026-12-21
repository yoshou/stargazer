/// @file ir_reconstruct_app.cpp
/// @brief Offline multi-camera IR 2D marker -> 3D marker reconstruction batch CLI.

#include <spdlog/spdlog.h>
#include <sqlite3.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <glm/glm.hpp>
#include <iostream>
#include <limits>
#include <map>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "coalsack/util/syncer.h"
#include "parameters.hpp"
#include "reconstruction.hpp"

namespace {

std::string format_camera_id(int cam_num) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%012d", cam_num);
  return std::string(buf);
}

std::vector<int> parse_camera_indices(const std::string& csv) {
  std::vector<int> out;
  std::stringstream ss(csv);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) {
      out.push_back(std::stoi(item));
    }
  }
  return out;
}

template <typename T>
void write_pod(std::ofstream& ofs, const T& val) {
  ofs.write(reinterpret_cast<const char*>(&val), sizeof(T));
}

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " --db <capture.db> --calib <parameters_ir.json> --output <out.bin>\n"
      << "Options:\n"
      << "  --db <path>               SQLite capture database with marker_<N> topics (required)\n"
      << "  --calib <path>            Stargazer IR parameters JSON (required)\n"
      << "  --output <path>           Output MK3D binary file (required)\n"
      << "  --cameras <csv>           Comma-separated 1-based camera indices (default: 1..20)\n"
      << "  --sync-interval-ms <ms>   approximate_time sync interval (default: 11.611)\n"
      << "  --start-s <sec>           Start offset in seconds from DB start (default: 0.0)\n"
      << "  --stop-s <sec>            Stop offset in seconds (<0 = end of DB, default: -1.0)\n"
      << "  --threads <N>             Worker thread count (default: hardware_concurrency)\n"
      << "  --min-views <N>           Minimum synced camera views per frame (default: 2)\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  std::string db_path;
  std::string calib_path;
  std::string output_path;
  std::vector<int> cam_indices;
  for (int i = 1; i <= 20; ++i) cam_indices.push_back(i);
  double sync_interval_ms = 11.611;
  double start_s = 0.0;
  double stop_s = -1.0;
  size_t num_threads = std::max<size_t>(1, std::thread::hardware_concurrency());
  size_t min_views = 2;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
      return argv[++i];
    };
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--db") {
      db_path = next();
    } else if (arg == "--calib") {
      calib_path = next();
    } else if (arg == "--output") {
      output_path = next();
    } else if (arg == "--cameras") {
      cam_indices = parse_camera_indices(next());
    } else if (arg == "--sync-interval-ms") {
      sync_interval_ms = std::stod(next());
    } else if (arg == "--start-s") {
      start_s = std::stod(next());
    } else if (arg == "--stop-s") {
      stop_s = std::stod(next());
    } else if (arg == "--threads") {
      num_threads = std::max<size_t>(1, static_cast<size_t>(std::stoul(next())));
    } else if (arg == "--min-views") {
      min_views = std::max<size_t>(2, static_cast<size_t>(std::stoul(next())));
    } else {
      std::cerr << "Unknown option: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  if (db_path.empty() || calib_path.empty() || output_path.empty()) {
    print_usage(argv[0]);
    return 1;
  }

  spdlog::set_level(spdlog::level::info);
  const auto wall_start = std::chrono::steady_clock::now();

  // 1. Load calibration parameters (cameras + scene axis).
  stargazer::parameters_t params(calib_path);
  params.load();

  std::vector<stargazer::camera_t> cameras;
  std::vector<std::string> cam_names;
  cameras.reserve(cam_indices.size());
  cam_names.reserve(cam_indices.size());
  for (int idx : cam_indices) {
    const std::string cid = format_camera_id(idx);
    cameras.push_back(std::get<stargazer::camera_t>(params.at(cid)));
    cam_names.push_back("camera" + std::to_string(idx));
  }
  const glm::mat4 axis = std::get<stargazer::scene_t>(params.at("scene")).axis;
  spdlog::info("Loaded {} IR cameras and scene axis from {}", cameras.size(), calib_path);

  // 2. Read all marker_<idx> messages in a single pass from SQLite.
  sqlite3* db = nullptr;
  if (sqlite3_open_v2(db_path.c_str(), &db, SQLITE_OPEN_READONLY | SQLITE_OPEN_NOMUTEX, nullptr) !=
      SQLITE_OK) {
    spdlog::error("Failed to open SQLite DB: {}", db_path);
    return 1;
  }

  // Global earliest timestamp in DB (matches load_marker_node.hpp).
  double global_t0 = std::numeric_limits<double>::infinity();
  {
    sqlite3_stmt* stmt = nullptr;
    sqlite3_prepare_v2(db, "SELECT timestamp FROM messages ORDER BY timestamp ASC LIMIT 1", -1,
                       &stmt, nullptr);
    if (sqlite3_step(stmt) == SQLITE_ROW) {
      global_t0 = sqlite3_column_double(stmt, 0);
    }
    sqlite3_finalize(stmt);
  }

  std::unordered_map<int64_t, size_t> topic_to_cam_idx;
  std::string in_clause;
  for (size_t c = 0; c < cam_indices.size(); ++c) {
    const std::string topic_name = "marker_" + std::to_string(cam_indices[c]);
    sqlite3_stmt* stmt = nullptr;
    sqlite3_prepare_v2(db, "SELECT id FROM topics WHERE name = ?", -1, &stmt, nullptr);
    sqlite3_bind_text(stmt, 1, topic_name.c_str(), -1, SQLITE_STATIC);
    if (sqlite3_step(stmt) == SQLITE_ROW) {
      const int64_t tid = sqlite3_column_int64(stmt, 0);
      topic_to_cam_idx[tid] = c;
      if (!in_clause.empty()) in_clause += ",";
      in_clause += std::to_string(tid);
    } else {
      spdlog::warn("Topic {} not found in {}", topic_name, db_path);
    }
    sqlite3_finalize(stmt);
  }

  if (topic_to_cam_idx.size() < 2) {
    spdlog::error("Fewer than 2 marker topics found in {}", db_path);
    sqlite3_close(db);
    return 1;
  }

  struct marker_event_t {
    double timestamp_ms = 0.0;
    size_t cam_idx = 0;
    int64_t row_id = 0;
    std::vector<glm::vec2> points;
  };

  std::vector<marker_event_t> events;
  events.reserve(450000);

  {
    std::string sql =
        "SELECT id, topic_id, timestamp, data FROM messages WHERE topic_id IN (" + in_clause + ")";
    if (start_s > 0.0) {
      const int64_t ts_lo =
          static_cast<int64_t>(std::floor(global_t0 + std::max(0.0, start_s - 0.5) * 1000.0));
      sql += " AND timestamp >= " + std::to_string(ts_lo);
    }
    if (stop_s >= 0.0) {
      const int64_t ts_hi = static_cast<int64_t>(std::ceil(global_t0 + (stop_s + 0.5) * 1000.0));
      sql += " AND timestamp <= " + std::to_string(ts_hi);
    }
    sql += " ORDER BY timestamp ASC, id ASC";

    sqlite3_stmt* stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql.c_str(), -1, &stmt, nullptr) != SQLITE_OK) {
      spdlog::error("SQLite prepare failed: {}", sqlite3_errmsg(db));
      sqlite3_close(db);
      return 1;
    }

    size_t rows = 0;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
      const int64_t row_id = sqlite3_column_int64(stmt, 0);
      const int64_t tid = sqlite3_column_int64(stmt, 1);
      const double ts_ms = sqlite3_column_double(stmt, 2);
      const char* txt = reinterpret_cast<const char*>(sqlite3_column_text(stmt, 3));
      const int len = sqlite3_column_bytes(stmt, 3);

      auto it = topic_to_cam_idx.find(tid);
      if (it == topic_to_cam_idx.end() || !txt || len <= 0) continue;

      marker_event_t ev;
      ev.timestamp_ms = ts_ms;
      ev.cam_idx = it->second;
      ev.row_id = row_id;

      const auto j = nlohmann::json::parse(txt, txt + len);
      const auto& pts = j["points"];
      ev.points.reserve(pts.size());
      for (const auto& p : pts) {
        ev.points.emplace_back(p["x"].get<float>(), p["y"].get<float>());
      }
      events.push_back(std::move(ev));
      ++rows;
      if (rows % 100000 == 0) {
        spdlog::info("Loaded {} marker messages...", rows);
      }
    }
    sqlite3_finalize(stmt);
  }
  sqlite3_close(db);

  spdlog::info(
      "Loaded {} total marker messages in {:.2f}s", events.size(),
      std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count());

  // 3. Synchronize views using Coalsack approximate_time stream_syncer.
  struct synced_bundle_t {
    double timestamp_ms = 0.0;
    std::vector<size_t> event_indices;
  };
  std::vector<synced_bundle_t> bundles;
  bundles.reserve(events.size() / std::max<size_t>(1, cameras.size()) + 1024);

  {
    std::vector<size_t> sync_ids(cameras.size());
    for (size_t i = 0; i < cameras.size(); ++i) sync_ids[i] = i;

    using syncer_t = coalsack::stream_syncer<size_t, size_t, coalsack::approximate_time>;
    syncer_t syncer;
    syncer.start(std::make_shared<typename syncer_t::callback_type>(
                     [&](const std::map<size_t, size_t>& frames) {
                       if (frames.size() < min_views) return;
                       const double ts_ms = events[frames.begin()->second].timestamp_ms;
                       const double rel_s = (ts_ms - global_t0) * 1e-3;
                       if (rel_s < start_s) return;
                       if (stop_s >= 0.0 && rel_s >= stop_s) return;

                       synced_bundle_t b;
                       b.timestamp_ms = ts_ms;
                       b.event_indices.reserve(frames.size());
                       for (const auto& [cid, ev_idx] : frames) {
                         (void)cid;
                         b.event_indices.push_back(ev_idx);
                       }
                       bundles.push_back(std::move(b));
                     }),
                 sync_ids);

    for (size_t i = 0; i < events.size(); ++i) {
      syncer.sync(events[i].cam_idx, i,
                  coalsack::approximate_time(events[i].timestamp_ms, sync_interval_ms));
    }
  }

  const size_t num_bundles = bundles.size();
  spdlog::info("Synchronized {} multi-view bundles (interval={:.3f}ms)", num_bundles,
               sync_interval_ms);

  if (num_bundles == 0) {
    spdlog::error("No synchronized frames produced.");
    return 1;
  }

  // 4. Reconstruct 3D markers in parallel using Stargazer's epipolar triangulation.
  std::vector<std::vector<glm::vec3>> recon_markers(num_bundles);
  std::atomic<size_t> next_idx{0};
  std::atomic<size_t> done_cnt{0};

  const auto recon_start = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  workers.reserve(num_threads);
  for (size_t t = 0; t < num_threads; ++t) {
    workers.emplace_back([&]() {
      while (true) {
        const size_t idx = next_idx.fetch_add(1);
        if (idx >= num_bundles) break;

        const auto& b = bundles[idx];
        std::vector<stargazer::camera_t> cam_list;
        std::vector<std::vector<glm::vec2>> cam_pts;
        cam_list.reserve(b.event_indices.size());
        cam_pts.reserve(b.event_indices.size());

        size_t total_pts = 0;
        for (size_t ev_idx : b.event_indices) {
          const auto& ev = events[ev_idx];
          cam_list.push_back(cameras[ev.cam_idx]);
          cam_pts.push_back(ev.points);
          total_pts += ev.points.size();
        }

        if (total_pts >= 2) {
          recon_markers[idx] = stargazer::reconstruction::reconstruct(cam_list, cam_pts, axis);
        }

        const size_t d = done_cnt.fetch_add(1) + 1;
        if (d % 2000 == 0 || d == num_bundles) {
          const double el =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - recon_start).count();
          spdlog::info("Reconstructed {}/{} frames ({:.1f} fps)", d, num_bundles,
                       static_cast<double>(d) / std::max(1e-6, el));
        }
      }
    });
  }
  for (auto& w : workers) w.join();

  // Compute summary stats and effective FPS.
  double est_fps = 90.0;
  if (num_bundles >= 2) {
    const double span_s = (bundles.back().timestamp_ms - bundles.front().timestamp_ms) * 1e-3;
    if (span_s > 0.0) {
      est_fps = static_cast<double>(num_bundles - 1) / span_s;
    }
  }

  size_t frames_with_30plus = 0;
  size_t total_m = 0;
  size_t max_m = 0;
  for (const auto& ms : recon_markers) {
    total_m += ms.size();
    max_m = std::max(max_m, ms.size());
    if (ms.size() >= 30) ++frames_with_30plus;
  }
  spdlog::info(
      "Reconstruction summary: {} frames, est_fps={:.3f}, avg_markers={:.1f}, max_markers={}, "
      "frames_with_>=30_markers={}",
      num_bundles, est_fps, static_cast<double>(total_m) / static_cast<double>(num_bundles), max_m,
      frames_with_30plus);

  // 5. Write MK3D binary file.
  const std::filesystem::path out_p(output_path);
  if (out_p.has_parent_path()) {
    std::filesystem::create_directories(out_p.parent_path());
  }
  std::ofstream ofs(output_path, std::ios::binary);
  if (!ofs.is_open()) {
    spdlog::error("Failed to open output file: {}", output_path);
    return 1;
  }

  const char magic[4] = {'M', 'K', '3', 'D'};
  ofs.write(magic, 4);
  const uint32_t version = 1;
  const uint32_t nf = static_cast<uint32_t>(num_bundles);
  const uint32_t nc = static_cast<uint32_t>(cameras.size());
  write_pod(ofs, version);
  write_pod(ofs, nf);
  write_pod(ofs, nc);
  write_pod(ofs, est_fps);
  write_pod(ofs, global_t0);

  for (size_t i = 0; i < num_bundles; ++i) {
    const uint64_t fno = static_cast<uint64_t>(i);
    const double ts_ms = bundles[i].timestamp_ms;
    const auto& ms = recon_markers[i];
    const uint32_t nm = static_cast<uint32_t>(ms.size());
    write_pod(ofs, fno);
    write_pod(ofs, ts_ms);
    write_pod(ofs, nm);
    for (const auto& p : ms) {
      const float xyz[3] = {p.x, p.y, p.z};
      ofs.write(reinterpret_cast<const char*>(xyz), sizeof(xyz));
    }
  }
  ofs.close();

  const double total_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
  spdlog::info("Wrote {} ({} frames) in {:.2f}s total", output_path, num_bundles, total_s);
  return 0;
}
