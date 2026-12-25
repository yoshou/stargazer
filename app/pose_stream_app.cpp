/// @file pose_stream_app.cpp
/// @brief Headless Stargazer multi-view pose primitive gRPC server and deterministic replay runner.

// clang-format off
#include <cstddef>
#include <cstdio>
#include <jpeglib.h>
// clang-format on
#include <spdlog/spdlog.h>
#include <sqlite3.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "coalsack/image/image_nodes.h"
#include "config.hpp"
#include "glm_serialize.hpp"
#include "messages.hpp"
#include "nodes/core/grpc_server_node.hpp"
#include "nodes/reconstruct/mvpose_reconstruct_node.hpp"
#include "parameters.hpp"
#include "pipeline.hpp"

namespace {

std::atomic_bool g_stop{false};

void signal_handler(int sig) {
  if (sig == SIGINT || sig == SIGTERM) {
    g_stop.store(true);
  }
}

// Decode a JPEG buffer directly into a BGR cv::Mat using libjpeg-turbo.
cv::Mat decode_jpeg_bgr(const uint8_t* data, size_t size) {
  if (!data || size == 0) {
    return {};
  }
  jpeg_decompress_struct cinfo{};
  jpeg_error_mgr jerr{};
  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_decompress(&cinfo);
  jpeg_mem_src(&cinfo, data, static_cast<unsigned long>(size));
  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) {
    jpeg_destroy_decompress(&cinfo);
    return {};
  }
  cinfo.out_color_space = JCS_RGB;
  jpeg_start_decompress(&cinfo);

  const int w = static_cast<int>(cinfo.output_width);
  const int h = static_cast<int>(cinfo.output_height);
  const int ch = static_cast<int>(cinfo.output_components);
  if (ch != 3) {
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return {};
  }

  cv::Mat bgr(h, w, CV_8UC3);
  std::vector<uint8_t> row_buf(static_cast<size_t>(w) * 3);
  while (cinfo.output_scanline < cinfo.output_height) {
    uint8_t* row_ptr = row_buf.data();
    const int y = static_cast<int>(cinfo.output_scanline);
    jpeg_read_scanlines(&cinfo, &row_ptr, 1);
    uint8_t* dst = bgr.ptr<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      dst[x * 3 + 0] = row_buf[x * 3 + 2];  // B
      dst[x * 3 + 1] = row_buf[x * 3 + 1];  // G
      dst[x * 3 + 2] = row_buf[x * 3 + 0];  // R
    }
  }
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);
  return bgr;
}

cv::Mat read_jpeg_file_bgr(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    return {};
  }
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                             std::istreambuf_iterator<char>());
  return decode_jpeg_bgr(bytes.data(), bytes.size());
}

// Load cameras in right-handed Y-up metres from either:
// (a) Stargazer parameters.json (camera_t + scene), or
// (b) Panoptic / rgb calibration.json (Y-down cm cameras converted via proper rotation
// diag(1,-1,-1)).
bool load_calibration_file(const std::string& path, const std::vector<std::string>& camera_filter,
                           std::map<std::string, stargazer::camera_t>& out_cameras,
                           glm::mat4& out_axis, int default_w, int default_h) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    spdlog::error("Failed to open calibration file: {}", path);
    return false;
  }
  const auto j = nlohmann::json::parse(ifs);
  out_cameras.clear();
  out_axis = glm::mat4(1.0f);

  // Format (b): calibration.json with top-level "cameras" array (Panoptic Y-down cm convention).
  if (j.contains("cameras") && j["cameras"].is_array()) {
    // Proper rotation S = diag(1, -1, -1) (det = +1) maps Panoptic Y-down to Stargazer Y-up.
    const double s_diag[3] = {1.0, -1.0, -1.0};
    for (const auto& c : j["cameras"]) {
      const std::string name = c["name"].get<std::string>();
      if (!camera_filter.empty() &&
          std::find(camera_filter.begin(), camera_filter.end(), name) == camera_filter.end()) {
        continue;
      }
      stargazer::camera_t cam{};
      cam.width = c.contains("resolution") ? c["resolution"][0].get<uint32_t>()
                                           : static_cast<uint32_t>(default_w);
      cam.height = c.contains("resolution") ? c["resolution"][1].get<uint32_t>()
                                            : static_cast<uint32_t>(default_h);
      cam.intrin.fx = static_cast<float>(c["K"][0][0].get<double>());
      cam.intrin.fy = static_cast<float>(c["K"][1][1].get<double>());
      cam.intrin.cx = static_cast<float>(c["K"][0][2].get<double>());
      cam.intrin.cy = static_cast<float>(c["K"][1][2].get<double>());
      const auto& d = c["distCoef"];
      for (size_t k = 0; k < std::min<size_t>(5, d.size()); ++k) {
        cam.intrin.coeffs[k] = static_cast<float>(d[k].get<double>());
      }

      for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
          const double r_val = c["R"][row][col].get<double>();
          // R_yup = R_pan * S^T -> column col multiplied by s_diag[col].
          cam.extrin.rotation[col][row] = static_cast<float>(r_val * s_diag[col]);
        }
        // Translation in Panoptic JSON is in cm; convert cm -> m (handles both [x,y,z] and
        // [[x],[y],[z]]).
        const auto& t_entry = c["t"][row];
        const double t_cm = t_entry.is_array() ? t_entry[0].get<double>() : t_entry.get<double>();
        cam.extrin.translation[row] = static_cast<float>(t_cm * 0.01);
      }
      out_cameras[name] = cam;
    }
    return !out_cameras.empty();
  }

  // Format (a): Stargazer parameters.json.
  for (const auto& [name, item] : j.items()) {
    if (!item.is_object() || !item.contains("type")) continue;
    const std::string type = item["type"].get<std::string>();
    if (type == "camera") {
      if (!camera_filter.empty() &&
          std::find(camera_filter.begin(), camera_filter.end(), name) == camera_filter.end()) {
        continue;
      }
      out_cameras[name] = item.get<stargazer::camera_t>();
    } else if (type == "scene" && name == "scene") {
      out_axis = item.get<stargazer::scene_t>().axis;
    }
  }
  return !out_cameras.empty();
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

std::shared_ptr<coalsack::frame_message<coalsack::object_message>> build_frame_msg(
    uint64_t frame_num, double tick_ms,
    const std::vector<std::tuple<std::string, cv::Mat, double>>& views) {
  coalsack::object_message obj;
  for (const auto& [name, img, view_ts_ms] : views) {
    if (img.empty()) continue;
    auto img_msg = std::make_shared<coalsack::image_frame_message>();
    coalsack::image cs_img(static_cast<uint32_t>(img.cols), static_cast<uint32_t>(img.rows),
                           static_cast<uint32_t>(img.elemSize()), static_cast<uint32_t>(img.step),
                           img.data);
    cs_img.set_format(coalsack::image_format::B8G8R8_UINT);
    img_msg->set_data(cs_img);
    img_msg->set_timestamp(view_ts_ms);
    img_msg->set_frame_number(frame_num);
    obj.add_field(name, img_msg);
  }
  auto frame_msg = std::make_shared<coalsack::frame_message<coalsack::object_message>>();
  frame_msg->set_data(obj);
  frame_msg->set_timestamp(tick_ms);
  frame_msg->set_frame_number(frame_num);
  return frame_msg;
}

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " [options]\n"
      << "Modes:\n"
      << "  --rgb-db <path>       Replay SQLite capture.db using Coalsack approximate_time_sync\n"
      << "  --panoptic-dir <dir>  Replay Panoptic hdImgs directory\n"
      << "  --config <json>       Run a Coalsack JSON pipeline headlessly\n"
      << "Common options:\n"
      << "  --calib <json>        Calibration file (calibration.json or parameters.json)\n"
      << "  --address <addr>      gRPC listen address (default: 0.0.0.0:50052)\n"
      << "  --model-dir <dir>     MIGraphX/MLP model directory (default: models/mvpose)\n"
      << "  --cameras <csv>       Comma-separated camera names to include\n"
      << "  --gpus <csv>          Comma-separated GPU device IDs (default: all visible)\n"
      << "  --start-s <sec>       RGB DB replay start offset in seconds (default: 6.0)\n"
      << "  --stop-s <sec>        RGB DB replay stop offset in seconds (default: 119.0)\n"
      << "  --fps <hz>            Panoptic timestamp rate (default: 29.97002997)\n"
      << "  --sync-interval-ms <ms> Coalsack approximate_time_sync interval (default: 33.833)\n"
      << "  --start-frame <n>     Panoptic first frame index (default: 0)\n"
      << "  --end-frame <n>       Panoptic inclusive last frame index (default: 0)\n"
      << "  --no-flip-tta         Disable Flip TTA\n"
      << "  --no-undistort-crops  Disable GPU crop undistortion\n"
      << "  --enable-appearance-association  Use MVPose appearance matching (default: off)\n"
      << "  --lossless            Block instead of dropping frames in gRPC queue\n"
      << "  --pace                Sleep between ticks to match real-time FPS\n"
      << "  --wait-subscriber     Wait for a SubscribePosePrimitives client before replay\n"
      << "  --linger-ms <ms>      Keep server alive after replay finishes (default: 1500)\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  std::string rgb_db;
  std::string panoptic_dir;
  std::string config_path;
  std::string calib_path;
  std::string address = "0.0.0.0:50052";
  std::string model_dir = "models/mvpose";
  std::vector<std::string> camera_filter;
  std::vector<int> gpu_devices;
  double start_s = 6.0;
  double stop_s = 119.0;
  double fps = 30000.0 / 1001.0;
  double sync_interval_ms = 33.833;
  int start_frame = 0;
  int end_frame = 0;
  bool flip_tta = true;
  bool undistort_crops = true;
  bool enable_appearance_association = false;
  bool lossless = false;
  bool pace = false;
  bool wait_subscriber = false;
  int linger_ms = 1500;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("Missing value for " + arg);
      return argv[++i];
    };
    if (arg == "-h" || arg == "--help") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--rgb-db") {
      rgb_db = next();
    } else if (arg == "--panoptic-dir") {
      panoptic_dir = next();
    } else if (arg == "--config") {
      config_path = next();
    } else if (arg == "--calib") {
      calib_path = next();
    } else if (arg == "--address") {
      address = next();
    } else if (arg == "--model-dir") {
      model_dir = next();
    } else if (arg == "--cameras") {
      camera_filter = split_csv(next());
    } else if (arg == "--gpus") {
      for (const auto& token : split_csv(next())) {
        gpu_devices.push_back(std::stoi(token));
      }
    } else if (arg == "--start-s") {
      start_s = std::stod(next());
    } else if (arg == "--stop-s") {
      stop_s = std::stod(next());
    } else if (arg == "--fps") {
      fps = std::stod(next());
    } else if (arg == "--sync-interval-ms") {
      sync_interval_ms = std::stod(next());
    } else if (arg == "--start-frame") {
      start_frame = std::stoi(next());
    } else if (arg == "--end-frame") {
      end_frame = std::stoi(next());
    } else if (arg == "--no-flip-tta") {
      flip_tta = false;
    } else if (arg == "--no-undistort-crops") {
      undistort_crops = false;
    } else if (arg == "--enable-appearance-association") {
      enable_appearance_association = true;
    } else if (arg == "--lossless") {
      lossless = true;
    } else if (arg == "--pace") {
      pace = true;
    } else if (arg == "--wait-subscriber") {
      wait_subscriber = true;
    } else if (arg == "--linger-ms") {
      linger_ms = std::stoi(next());
    } else {
      std::cerr << "Unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  std::signal(SIGINT, signal_handler);
  std::signal(SIGTERM, signal_handler);
  spdlog::set_level(spdlog::level::info);

  // Mode 1: Generic headless Coalsack JSON pipeline.
  if (!config_path.empty()) {
    auto params = std::make_shared<stargazer::parameters_t>(calib_path);
    if (!calib_path.empty()) {
      params->load();
    }
    stargazer::configuration cfg(config_path);
    stargazer::pipeline pipe(params);
    auto nodes = cfg.get_nodes();
    if (enable_appearance_association) {
      for (auto& node : nodes) {
        if (node.get_type() == stargazer::node_type::mvpose_reconstruction) {
          node.params["enable_appearance_association"] = true;
        }
      }
    }
    pipe.run(nodes);
    pipe.start();
    spdlog::info("Running headless pipeline from {}", config_path);
    while (!g_stop.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    pipe.pause();
    pipe.stop();
    return 0;
  }

  if (rgb_db.empty() && panoptic_dir.empty()) {
    print_usage(argv[0]);
    return 1;
  }

  const int default_w = !rgb_db.empty() ? 960 : 1920;
  const int default_h = !rgb_db.empty() ? 540 : 1080;
  std::map<std::string, stargazer::camera_t> cameras;
  glm::mat4 axis(1.0f);
  if (!load_calibration_file(calib_path, camera_filter, cameras, axis, default_w, default_h)) {
    return 1;
  }

  // Assemble production mvpose_reconstruct_node -> grpc_server_node pair.
  auto reconstruct_node = std::make_shared<stargazer::mvpose_reconstruct_node>();
  reconstruct_node->set_model_dir(model_dir);
  reconstruct_node->set_flip_tta(flip_tta);
  reconstruct_node->set_undistort_crops(undistort_crops);
  reconstruct_node->set_enable_appearance_association(enable_appearance_association);
  if (!gpu_devices.empty()) {
    reconstruct_node->set_gpu_devices(gpu_devices);
  }
  reconstruct_node->set_cameras(cameras);
  reconstruct_node->set_axis(axis);
  reconstruct_node->initialize();

  auto grpc_node = std::make_shared<stargazer::grpc_server_node>();
  grpc_node->set_address(address);
  grpc_node->set_lossless(lossless);
  grpc_node->set_input(reconstruct_node->get_output(), "pose_primitives");
  grpc_node->initialize();
  grpc_node->run();
  grpc_node->publish_calibration(1, cameras, axis);

  if (wait_subscriber) {
    spdlog::info("Waiting for PosePrimitives gRPC subscriber on {}...", address);
    while (!g_stop.load() && grpc_node->get_pose_subscriber_count() == 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (g_stop.load()) {
      grpc_node->stop();
      grpc_node->finalize();
      return 0;
    }
    spdlog::info("Subscriber connected; starting stream");
  }

  const auto wall_start = std::chrono::steady_clock::now();
  uint64_t frames_sent = 0;

  if (!rgb_db.empty()) {
    sqlite3* db = nullptr;
    if (sqlite3_open_v2(rgb_db.c_str(), &db, SQLITE_OPEN_READONLY, nullptr) != SQLITE_OK) {
      spdlog::error("Failed to open SQLite DB: {}", rgb_db);
      grpc_node->stop();
      return 1;
    }

    // Load all image message metadata and synchronize using Coalsack's existing
    // approximate_time stream_syncer (matching approximate_time_sync_node).
    struct db_event_t {
      double timestamp_ms = 0.0;
      std::string camera_name;
      int64_t row_id = -1;
    };

    std::vector<std::string> cam_names;
    std::vector<db_event_t> events;
    double global_t0 = std::numeric_limits<double>::infinity();

    for (const auto& [cam_name, _] : cameras) {
      const std::string topic_name = "image_" + cam_name;
      int topic_id = -1;

      sqlite3_stmt* tstmt = nullptr;
      sqlite3_prepare_v2(db, "SELECT id FROM topics WHERE name = ?", -1, &tstmt, nullptr);
      sqlite3_bind_text(tstmt, 1, topic_name.c_str(), -1, SQLITE_STATIC);
      if (sqlite3_step(tstmt) == SQLITE_ROW) {
        topic_id = sqlite3_column_int(tstmt, 0);
      }
      sqlite3_finalize(tstmt);

      if (topic_id < 0) {
        spdlog::warn("Topic {} not found in {}", topic_name, rgb_db);
        continue;
      }
      cam_names.push_back(cam_name);

      sqlite3_stmt* rstmt = nullptr;
      sqlite3_prepare_v2(
          db, "SELECT id, timestamp FROM messages WHERE topic_id = ? ORDER BY timestamp, id", -1,
          &rstmt, nullptr);
      sqlite3_bind_int(rstmt, 1, topic_id);
      while (sqlite3_step(rstmt) == SQLITE_ROW) {
        const int64_t row_id = sqlite3_column_int64(rstmt, 0);
        const double ts_ms = sqlite3_column_double(rstmt, 1);
        global_t0 = std::min(global_t0, ts_ms);
        events.push_back({ts_ms, cam_name, row_id});
      }
      sqlite3_finalize(rstmt);
    }

    std::sort(events.begin(), events.end(), [](const db_event_t& a, const db_event_t& b) {
      if (a.timestamp_ms != b.timestamp_ms) return a.timestamp_ms < b.timestamp_ms;
      if (a.camera_name != b.camera_name) return a.camera_name < b.camera_name;
      return a.row_id < b.row_id;
    });

    struct synced_bundle_t {
      double rel_ts_ms = 0.0;
      std::vector<std::tuple<std::string, int64_t, double>> entries;
    };
    std::vector<synced_bundle_t> bundles;

    using sync_payload_t = std::pair<int64_t, double>;
    using syncer_t =
        coalsack::stream_syncer<sync_payload_t, std::string, coalsack::approximate_time>;
    syncer_t syncer;
    syncer.start(std::make_shared<typename syncer_t::callback_type>(
                     [&](const std::map<std::string, sync_payload_t>& frames) {
                       if (frames.size() < 2) {
                         return;
                       }
                       // Match object_to_frame_node: bundle timestamp comes from first field in
                       // sorted map.
                       const double bundle_ts_ms = frames.begin()->second.second;
                       const double rel_ms = bundle_ts_ms - global_t0;
                       if (rel_ms < start_s * 1000.0 || rel_ms >= stop_s * 1000.0) {
                         return;
                       }
                       synced_bundle_t b;
                       b.rel_ts_ms = rel_ms;
                       b.entries.reserve(frames.size());
                       for (const auto& [cname, payload] : frames) {
                         b.entries.emplace_back(cname, payload.first, payload.second - global_t0);
                       }
                       bundles.push_back(std::move(b));
                     }),
                 cam_names);

    for (const auto& ev : events) {
      syncer.sync(ev.camera_name, {ev.row_id, ev.timestamp_ms},
                  coalsack::approximate_time(ev.timestamp_ms, sync_interval_ms));
    }

    sqlite3_stmt* blob_stmt = nullptr;
    sqlite3_prepare_v2(db, "SELECT data FROM messages WHERE id = ?", -1, &blob_stmt, nullptr);

    const size_t num_bundles = bundles.size();
    spdlog::info(
        "Replaying RGB DB {} ({} approximate_time_sync bundles, interval={:.3f}ms, "
        "{:.2f}s..{:.2f}s)",
        rgb_db, num_bundles, sync_interval_ms, start_s, stop_s);

    auto decode_bundle = [&](size_t idx) {
      const auto& bundle = bundles[idx];
      std::vector<std::pair<size_t, std::vector<uint8_t>>> to_decode;
      to_decode.reserve(bundle.entries.size());

      for (size_t k = 0; k < bundle.entries.size(); ++k) {
        const int64_t row_id = std::get<1>(bundle.entries[k]);
        sqlite3_reset(blob_stmt);
        sqlite3_bind_int64(blob_stmt, 1, row_id);
        if (sqlite3_step(blob_stmt) == SQLITE_ROW) {
          const uint8_t* ptr = static_cast<const uint8_t*>(sqlite3_column_blob(blob_stmt, 0));
          const int len = sqlite3_column_bytes(blob_stmt, 0);
          to_decode.emplace_back(k, std::vector<uint8_t>(ptr, ptr + len));
        }
      }

      return std::async(std::launch::async, [to_decode = std::move(to_decode), bundle, idx]() {
        std::vector<std::future<cv::Mat>> futs;
        futs.reserve(to_decode.size());
        for (const auto& [k, bytes] : to_decode) {
          (void)k;
          futs.push_back(std::async(std::launch::async, [&bytes]() {
            return decode_jpeg_bgr(bytes.data(), bytes.size());
          }));
        }
        std::vector<std::tuple<std::string, cv::Mat, double>> views;
        views.reserve(to_decode.size());
        for (size_t m = 0; m < to_decode.size(); ++m) {
          cv::Mat img = futs[m].get();
          if (!img.empty()) {
            const size_t k = to_decode[m].first;
            views.emplace_back(std::get<0>(bundle.entries[k]), std::move(img),
                               std::get<2>(bundle.entries[k]));
          }
        }
        return build_frame_msg(static_cast<uint64_t>(idx), bundle.rel_ts_ms, views);
      });
    };

    const double first_rel_ms = bundles.empty() ? 0.0 : bundles.front().rel_ts_ms;
    const auto replay_start = std::chrono::steady_clock::now();

    std::future<std::shared_ptr<coalsack::frame_message<coalsack::object_message>>> next_frame;
    if (num_bundles > 0) {
      next_frame = decode_bundle(0);
    }

    for (size_t i = 0; i < num_bundles && !g_stop.load(); ++i) {
      auto frame_msg = next_frame.get();
      if (i + 1 < num_bundles) {
        next_frame = decode_bundle(i + 1);
      }

      if (pace) {
        const auto deadline = replay_start + std::chrono::duration<double>(
                                                 (bundles[i].rel_ts_ms - first_rel_ms) * 1e-3);
        std::this_thread::sleep_until(deadline);
      }

      reconstruct_node->process("default", frame_msg);
      ++frames_sent;

      if (frames_sent % 500 == 0 || i + 1 == num_bundles) {
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - replay_start).count();
        spdlog::info("Streamed {}/{} frames ({:.1f} fps)", frames_sent, num_bundles,
                     static_cast<double>(frames_sent) / std::max(1e-6, elapsed_s));
      }
    }
    if (next_frame.valid()) {
      (void)next_frame.get();
    }

    sqlite3_finalize(blob_stmt);
    sqlite3_close(db);
  } else if (!panoptic_dir.empty()) {
    std::vector<std::string> cam_names;
    for (const auto& [name, _] : cameras) {
      cam_names.push_back(name);
    }
    const int total = std::max(0, end_frame - start_frame + 1);
    spdlog::info("Replaying Panoptic {} (frames {}..{}, {} views)", panoptic_dir, start_frame,
                 end_frame, cam_names.size());

    auto load_panoptic_frame = [&](int f) {
      return std::async(std::launch::async, [&, f]() {
        std::vector<std::future<cv::Mat>> futs;
        futs.reserve(cam_names.size());
        for (const auto& cname : cam_names) {
          char bmp_name[64];
          char jpg_name[64];
          std::snprintf(bmp_name, sizeof(bmp_name), "%s_%08d.bmp", cname.c_str(), f);
          std::snprintf(jpg_name, sizeof(jpg_name), "%s_%08d.jpg", cname.c_str(), f);
          const auto bmp_path = std::filesystem::path(panoptic_dir) / cname / bmp_name;
          const auto jpg_path = std::filesystem::path(panoptic_dir) / cname / jpg_name;
          futs.push_back(std::async(std::launch::async, [bmp_path, jpg_path]() {
            if (std::filesystem::exists(bmp_path)) {
              return cv::imread(bmp_path.string(), cv::IMREAD_COLOR);
            }
            return read_jpeg_file_bgr(jpg_path.string());
          }));
        }

        const double ts_ms = static_cast<double>(f) * (1000.0 / fps);
        std::vector<std::tuple<std::string, cv::Mat, double>> views;
        views.reserve(cam_names.size());
        for (size_t c = 0; c < cam_names.size(); ++c) {
          cv::Mat img = futs[c].get();
          if (!img.empty()) {
            views.emplace_back(cam_names[c], std::move(img), ts_ms);
          }
        }
        return build_frame_msg(static_cast<uint64_t>(f), ts_ms, views);
      });
    };

    std::future<std::shared_ptr<coalsack::frame_message<coalsack::object_message>>> next_frame;
    if (start_frame <= end_frame) {
      next_frame = load_panoptic_frame(start_frame);
    }

    for (int f = start_frame; f <= end_frame && !g_stop.load(); ++f) {
      auto frame_msg = next_frame.get();
      if (f + 1 <= end_frame) {
        next_frame = load_panoptic_frame(f + 1);
      }

      if (pace) {
        const auto deadline =
            wall_start + std::chrono::duration<double>(static_cast<double>(f - start_frame) / fps);
        std::this_thread::sleep_until(deadline);
      }

      reconstruct_node->process("default", frame_msg);
      ++frames_sent;

      if (frames_sent % 100 == 0 || f == end_frame) {
        const double elapsed_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        spdlog::info("Streamed {}/{} Panoptic frames ({:.1f} fps)", frames_sent, total,
                     static_cast<double>(frames_sent) / std::max(1e-6, elapsed_s));
      }
    }
    if (next_frame.valid()) {
      (void)next_frame.get();
    }
  }

  const double elapsed_s =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
  spdlog::info("Finished streaming {} frames in {:.2f}s ({:.2f} fps)", frames_sent, elapsed_s,
               static_cast<double>(frames_sent) / std::max(1e-6, elapsed_s));

  if (linger_ms > 0) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(linger_ms);
    while (!g_stop.load() && std::chrono::steady_clock::now() < deadline) {
      if (wait_subscriber && grpc_node->get_pose_subscriber_count() == 0) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }
  grpc_node->stop();
  grpc_node->finalize();
  return 0;
}
