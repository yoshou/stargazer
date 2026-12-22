/// @file grpc_server_node.hpp
/// @brief gRPC sensor data server node supporting spheres, calibration snapshots, and pose
///        primitives.
/// @ingroup core_nodes
#pragma once

#include <grpc/grpc.h>
#include <grpcpp/security/server_credentials.h>
#include <grpcpp/server.h>
#include <grpcpp/server_builder.h>
#include <grpcpp/server_context.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <glm/glm.hpp>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "coalsack/core/graph_proc.h"
#include "messages.hpp"
#include "sensor.grpc.pb.h"

namespace stargazer {

using namespace coalsack;

static std::string read_text_file(const std::string& filename) {
  std::ifstream ifs(filename.c_str());
  return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

class SensorServiceImpl final : public Sensor::Service {
  struct sphere_subscriber_t {
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<SphereMessage> queue;
    bool closed = false;
  };

  struct calib_subscriber_t {
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<CalibrationSnapshot> queue;
    bool closed = false;
  };

  struct pose_subscriber_t {
    bool include_2d = true;
    bool include_3d = true;
    KeypointLayout layout = KEYPOINT_LAYOUT_COCO_WHOLEBODY_65;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<PosePrimitiveFrame> queue;
    bool closed = false;
  };

  std::mutex mtx_;
  std::vector<std::shared_ptr<sphere_subscriber_t>> sphere_subs_;
  std::vector<std::shared_ptr<calib_subscriber_t>> calib_subs_;
  std::vector<std::shared_ptr<pose_subscriber_t>> pose_subs_;
  std::optional<CalibrationSnapshot> latest_calibration_;
  bool lossless_ = false;
  size_t max_queue_size_ = 2;
  std::atomic_bool shutdown_{false};

  std::vector<std::function<void(const std::string&, int64_t, const std::vector<se3>&)>>
      se3_received_;
  std::vector<std::function<void(const std::string&, int64_t, const std::vector<camera_image>&)>>
      camera_image_received_;
  std::vector<std::function<void(const std::string&, int64_t, const std::vector<inertial>&)>>
      inertial_received_;

  static PosePrimitiveFrame filter_pose_frame(const PosePrimitiveFrame& src, bool include_2d,
                                              bool include_3d) {
    if (include_2d && include_3d) {
      return src;
    }
    PosePrimitiveFrame out;
    out.set_frame_number(src.frame_number());
    out.set_timestamp_us(src.timestamp_us());
    out.set_calibration_version(src.calibration_version());
    out.set_layout(src.layout());
    if (include_2d) {
      out.mutable_views()->CopyFrom(src.views());
    }
    if (include_3d) {
      out.mutable_persons()->CopyFrom(src.persons());
    }
    return out;
  }

 public:
  void set_lossless(bool lossless, size_t max_queue_size = 2) {
    std::lock_guard<std::mutex> lock(mtx_);
    lossless_ = lossless;
    max_queue_size_ = std::max<size_t>(1, max_queue_size);
  }

  void shutdown_streams() {
    shutdown_.store(true);
    std::lock_guard<std::mutex> lock(mtx_);
    for (auto& sub : sphere_subs_) {
      std::lock_guard<std::mutex> sl(sub->mtx);
      sub->closed = true;
      sub->cv.notify_all();
    }
    for (auto& sub : calib_subs_) {
      std::lock_guard<std::mutex> sl(sub->mtx);
      sub->closed = true;
      sub->cv.notify_all();
    }
    for (auto& sub : pose_subs_) {
      std::lock_guard<std::mutex> sl(sub->mtx);
      sub->closed = true;
      sub->cv.notify_all();
    }
  }

  size_t pose_subscriber_count() {
    std::lock_guard<std::mutex> lock(mtx_);
    return pose_subs_.size();
  }

  void notify_sphere(const std::string& name, int64_t timestamp,
                     const std::vector<glm::vec3>& spheres) {
    SphereMessage response;
    response.set_name(name);
    response.set_timestamp(timestamp);
    auto* mutable_values = response.mutable_values();
    for (const auto& sphere : spheres) {
      auto* val = mutable_values->Add();
      val->mutable_point()->set_x(sphere.x);
      val->mutable_point()->set_y(sphere.y);
      val->mutable_point()->set_z(sphere.z);
      val->set_radius(0.02);
    }

    std::vector<std::shared_ptr<sphere_subscriber_t>> subs;
    bool lossless;
    size_t max_q;
    {
      std::lock_guard<std::mutex> lock(mtx_);
      subs = sphere_subs_;
      lossless = lossless_;
      max_q = max_queue_size_;
    }
    for (auto& sub : subs) {
      std::unique_lock<std::mutex> sl(sub->mtx);
      if (lossless) {
        sub->cv.wait(sl,
                     [&] { return sub->closed || shutdown_.load() || sub->queue.size() < max_q; });
      } else {
        while (sub->queue.size() >= max_q) sub->queue.pop_front();
      }
      if (sub->closed || shutdown_.load()) continue;
      sub->queue.push_back(response);
      sub->cv.notify_one();
    }
  }

  void notify_calibration(const CalibrationSnapshot& snapshot) {
    std::vector<std::shared_ptr<calib_subscriber_t>> subs;
    {
      std::lock_guard<std::mutex> lock(mtx_);
      latest_calibration_ = snapshot;
      subs = calib_subs_;
    }
    for (auto& sub : subs) {
      std::lock_guard<std::mutex> sl(sub->mtx);
      if (sub->closed) continue;
      sub->queue.push_back(snapshot);
      sub->cv.notify_one();
    }
  }

  void notify_pose_primitives(const PosePrimitiveFrame& frame) {
    std::vector<std::shared_ptr<pose_subscriber_t>> subs;
    bool lossless = false;
    size_t max_q = 2;
    {
      std::lock_guard<std::mutex> lock(mtx_);
      subs = pose_subs_;
      lossless = lossless_;
      max_q = max_queue_size_;
    }

    for (auto& sub : subs) {
      PosePrimitiveFrame filtered = filter_pose_frame(frame, sub->include_2d, sub->include_3d);
      std::unique_lock<std::mutex> sl(sub->mtx);
      if (sub->closed) continue;
      if (lossless) {
        sub->cv.wait(sl, [&] {
          return sub->closed || shutdown_.load() || sub->queue.size() < std::max<size_t>(max_q, 64);
        });
        if (sub->closed || shutdown_.load()) continue;
      } else {
        while (sub->queue.size() >= max_q) {
          sub->queue.pop_front();
        }
      }
      sub->queue.push_back(std::move(filtered));
      sub->cv.notify_one();
    }
  }

  void receive_se3(std::function<void(const std::string&, int64_t, const std::vector<se3>&)> f) {
    se3_received_.push_back(std::move(f));
  }

  void receive_camera_image(
      std::function<void(const std::string&, int64_t, const std::vector<camera_image>&)> f) {
    camera_image_received_.push_back(std::move(f));
  }

  void receive_inertial(
      std::function<void(const std::string&, int64_t, const std::vector<inertial>&)> f) {
    inertial_received_.push_back(std::move(f));
  }

  grpc::Status SubscribeSphere(grpc::ServerContext* context,
                               [[maybe_unused]] const SubscribeRequest* request,
                               grpc::ServerWriter<SphereMessage>* writer) override {
    auto sub = std::make_shared<sphere_subscriber_t>();
    {
      std::lock_guard<std::mutex> lock(mtx_);
      sphere_subs_.push_back(sub);
    }

    while (!context->IsCancelled() && !shutdown_.load()) {
      SphereMessage msg;
      {
        std::unique_lock<std::mutex> sl(sub->mtx);
        sub->cv.wait_for(sl, std::chrono::milliseconds(100), [&] {
          return !sub->queue.empty() || sub->closed || shutdown_.load() || context->IsCancelled();
        });
        if (sub->queue.empty()) {
          if (sub->closed || shutdown_.load() || context->IsCancelled()) break;
          continue;
        }
        msg = std::move(sub->queue.front());
        sub->queue.pop_front();
        sub->cv.notify_all();
      }
      if (!writer->Write(msg)) {
        break;
      }
    }

    {
      std::lock_guard<std::mutex> sl(sub->mtx);
      sub->closed = true;
      sub->cv.notify_all();
    }
    {
      std::lock_guard<std::mutex> lock(mtx_);
      sphere_subs_.erase(std::remove(sphere_subs_.begin(), sphere_subs_.end(), sub),
                         sphere_subs_.end());
    }
    return grpc::Status::OK;
  }

  grpc::Status SubscribeCalibration(grpc::ServerContext* context,
                                    [[maybe_unused]] const SubscribeRequest* request,
                                    grpc::ServerWriter<CalibrationSnapshot>* writer) override {
    auto sub = std::make_shared<calib_subscriber_t>();
    {
      std::lock_guard<std::mutex> lock(mtx_);
      if (latest_calibration_.has_value()) {
        sub->queue.push_back(*latest_calibration_);
      }
      calib_subs_.push_back(sub);
    }

    while (!context->IsCancelled() && !shutdown_.load()) {
      CalibrationSnapshot snap;
      {
        std::unique_lock<std::mutex> sl(sub->mtx);
        sub->cv.wait_for(sl, std::chrono::milliseconds(100), [&] {
          return !sub->queue.empty() || sub->closed || shutdown_.load() || context->IsCancelled();
        });
        if (sub->queue.empty()) {
          if (sub->closed || shutdown_.load() || context->IsCancelled()) break;
          continue;
        }
        snap = std::move(sub->queue.front());
        sub->queue.pop_front();
      }
      if (!writer->Write(snap)) {
        break;
      }
    }

    {
      std::lock_guard<std::mutex> sl(sub->mtx);
      sub->closed = true;
    }
    {
      std::lock_guard<std::mutex> lock(mtx_);
      calib_subs_.erase(std::remove(calib_subs_.begin(), calib_subs_.end(), sub),
                        calib_subs_.end());
    }
    return grpc::Status::OK;
  }

  grpc::Status SubscribePosePrimitives(grpc::ServerContext* context,
                                       const PosePrimitiveSubscribeRequest* request,
                                       grpc::ServerWriter<PosePrimitiveFrame>* writer) override {
    auto sub = std::make_shared<pose_subscriber_t>();
    // Default to both layers enabled if neither flag is set by caller.
    if (!request->include_2d() && !request->include_3d()) {
      sub->include_2d = true;
      sub->include_3d = true;
    } else {
      sub->include_2d = request->include_2d();
      sub->include_3d = request->include_3d();
    }
    sub->layout = (request->layout() == KEYPOINT_LAYOUT_UNSPECIFIED)
                      ? KEYPOINT_LAYOUT_COCO_WHOLEBODY_65
                      : request->layout();

    {
      std::lock_guard<std::mutex> lock(mtx_);
      pose_subs_.push_back(sub);
    }

    while (!context->IsCancelled()) {
      PosePrimitiveFrame frame;
      {
        std::unique_lock<std::mutex> sl(sub->mtx);
        sub->cv.wait_for(sl, std::chrono::milliseconds(100), [&] {
          return !sub->queue.empty() || sub->closed || shutdown_.load() || context->IsCancelled();
        });
        if (sub->queue.empty()) {
          if (sub->closed || shutdown_.load() || context->IsCancelled()) break;
          continue;
        }
        frame = std::move(sub->queue.front());
        sub->queue.pop_front();
        sub->cv.notify_all();
      }
      if (!writer->Write(frame)) {
        break;
      }
    }

    {
      std::lock_guard<std::mutex> sl(sub->mtx);
      sub->closed = true;
      sub->cv.notify_all();
    }
    {
      std::lock_guard<std::mutex> lock(mtx_);
      pose_subs_.erase(std::remove(pose_subs_.begin(), pose_subs_.end(), sub), pose_subs_.end());
    }
    return grpc::Status::OK;
  }

  grpc::Status PublishSE3([[maybe_unused]] grpc::ServerContext* context,
                          grpc::ServerReader<SE3Message>* reader,
                          [[maybe_unused]] google::protobuf::Empty* response) override {
    SE3Message data;
    while (reader->Read(&data)) {
      const auto name = data.name();
      const auto timestamp = data.timestamp();
      const auto& values = data.values();
      std::vector<se3> se3_list;
      for (const auto& value : values) {
        se3_list.push_back(
            {{static_cast<float>(value.t().x()), static_cast<float>(value.t().y()),
              static_cast<float>(value.t().z())},
             {static_cast<float>(value.q().x()), static_cast<float>(value.q().y()),
              static_cast<float>(value.q().z()), static_cast<float>(value.q().w())}});
      }
      for (const auto& f : se3_received_) {
        f(name, timestamp, se3_list);
      }
    }
    return grpc::Status::OK;
  }

  grpc::Status PublishCameraImage([[maybe_unused]] grpc::ServerContext* context,
                                  grpc::ServerReader<CameraImageMessage>* reader,
                                  [[maybe_unused]] google::protobuf::Empty* response) override {
    CameraImageMessage data;
    while (reader->Read(&data)) {
      const auto name = data.name();
      const auto timestamp = data.timestamp();
      const auto& values = data.values();
      std::vector<camera_image> images;
      for (const auto& value : values) {
        camera_image img;
        img.image_data.assign(value.image_data().begin(), value.image_data().end());
        img.image_size = glm::ivec2(value.image_size().x(), value.image_size().y());
        img.format = static_cast<image_data_format>(value.format());
        img.intrinsics.focal_length =
            glm::vec2(value.intrinsics().focal_length().x(), value.intrinsics().focal_length().y());
        img.intrinsics.principal_point = glm::vec2(value.intrinsics().principal_point().x(),
                                                   value.intrinsics().principal_point().y());
        img.intrinsics.image_size =
            glm::ivec2(value.intrinsics().image_size().x(), value.intrinsics().image_size().y());
        img.intrinsics.distortion.k1 = value.intrinsics().distortion().k1();
        img.intrinsics.distortion.k2 = value.intrinsics().distortion().k2();
        img.intrinsics.distortion.p1 = value.intrinsics().distortion().p1();
        img.intrinsics.distortion.p2 = value.intrinsics().distortion().p2();
        img.intrinsics.distortion.k3 = value.intrinsics().distortion().k3();
        images.push_back(img);
      }
      for (const auto& f : camera_image_received_) {
        f(name, timestamp, images);
      }
    }
    return grpc::Status::OK;
  }

  grpc::Status PublishInertial([[maybe_unused]] grpc::ServerContext* context,
                               grpc::ServerReader<InertialMessage>* reader,
                               [[maybe_unused]] google::protobuf::Empty* response) override {
    InertialMessage data;
    while (reader->Read(&data)) {
      const auto name = data.name();
      const auto timestamp = data.timestamp();
      const auto& values = data.values();
      std::vector<inertial> samples;
      for (const auto& value : values) {
        inertial sample;
        sample.acceleration = glm::vec3(static_cast<float>(value.acceleration().x()),
                                        static_cast<float>(value.acceleration().y()),
                                        static_cast<float>(value.acceleration().z()));
        sample.gyroscope = glm::vec3(static_cast<float>(value.gyroscope().x()),
                                     static_cast<float>(value.gyroscope().y()),
                                     static_cast<float>(value.gyroscope().z()));
        sample.magnetometer = glm::vec3(static_cast<float>(value.magnetometer().x()),
                                        static_cast<float>(value.magnetometer().y()),
                                        static_cast<float>(value.magnetometer().z()));
        sample.gravity = glm::vec3(static_cast<float>(value.gravity().x()),
                                   static_cast<float>(value.gravity().y()),
                                   static_cast<float>(value.gravity().z()));
        samples.push_back(sample);
      }
      for (const auto& f : inertial_received_) {
        f(name, timestamp, samples);
      }
    }
    return grpc::Status::OK;
  }
};

class grpc_server {
  std::string server_address_;
  bool tls_enabled_ = false;
  std::string ca_cert_path_ = "../data/ca.crt";
  std::string server_cert_path_ = "../data/server.crt";
  std::string server_key_path_ = "../data/server.key";
  std::atomic_bool running_{false};
  std::shared_ptr<std::thread> server_th_;
  std::unique_ptr<grpc::Server> server_;
  std::unique_ptr<SensorServiceImpl> service_;

 public:
  explicit grpc_server(const std::string& server_address, bool tls_enabled = false)
      : server_address_(server_address),
        tls_enabled_(tls_enabled),
        service_(std::make_unique<SensorServiceImpl>()) {}

  ~grpc_server() { stop(); }

  void set_tls(bool enabled, const std::string& ca_path = "", const std::string& cert_path = "",
               const std::string& key_path = "") {
    tls_enabled_ = enabled;
    if (!ca_path.empty()) ca_cert_path_ = ca_path;
    if (!cert_path.empty()) server_cert_path_ = cert_path;
    if (!key_path.empty()) server_key_path_ = key_path;
  }

  void set_lossless(bool lossless, size_t max_queue_size = 2) {
    if (service_) {
      service_->set_lossless(lossless, max_queue_size);
    }
  }

  size_t pose_subscriber_count() const { return service_ ? service_->pose_subscriber_count() : 0; }

  void run() {
    running_.store(true);

    grpc::ServerBuilder builder;
    if (tls_enabled_) {
      std::string ca_crt_content = read_text_file(ca_cert_path_);
      std::string server_crt_content = read_text_file(server_cert_path_);
      std::string server_key_content = read_text_file(server_key_path_);

      grpc::SslServerCredentialsOptions ssl_options;
      grpc::SslServerCredentialsOptions::PemKeyCertPair key_cert = {server_key_content,
                                                                    server_crt_content};
      ssl_options.pem_root_certs = ca_crt_content;
      ssl_options.pem_key_cert_pairs.push_back(key_cert);
      builder.AddListeningPort(server_address_, grpc::SslServerCredentials(ssl_options));
    } else {
      builder.AddListeningPort(server_address_, grpc::InsecureServerCredentials());
    }
    builder.RegisterService(service_.get());
    server_ = builder.BuildAndStart();
    if (!server_) {
      throw std::runtime_error("grpc_server: failed to bind " + server_address_);
    }
    spdlog::info("Server listening on {}", server_address_);
    server_th_.reset(new std::thread([this]() { server_->Wait(); }));
  }

  void stop() {
    if (running_.exchange(false)) {
      if (service_) {
        service_->shutdown_streams();
      }
      if (server_) {
        server_->Shutdown(std::chrono::system_clock::now() + std::chrono::milliseconds(500));
        if (server_th_ && server_th_->joinable()) {
          server_th_->join();
        }
        server_.reset();
      }
    }
  }

  void notify_sphere(const std::string& name, int64_t timestamp,
                     const std::vector<glm::vec3>& spheres) {
    if (running_.load() && service_) {
      service_->notify_sphere(name, timestamp, spheres);
    }
  }

  void notify_calibration(const CalibrationSnapshot& snapshot) {
    if (running_.load() && service_) {
      service_->notify_calibration(snapshot);
    }
  }

  void notify_pose_primitives(const PosePrimitiveFrame& frame) {
    if (running_.load() && service_) {
      service_->notify_pose_primitives(frame);
    }
  }

  void receive_se3(std::function<void(const std::string&, int64_t, const std::vector<se3>&)> f) {
    service_->receive_se3(std::move(f));
  }

  void receive_camera_image(
      std::function<void(const std::string&, int64_t, const std::vector<camera_image>&)> f) {
    service_->receive_camera_image(std::move(f));
  }

  void receive_inertial(
      std::function<void(const std::string&, int64_t, const std::vector<inertial>&)> f) {
    service_->receive_inertial(std::move(f));
  }
};

// Helper to build a CalibrationSnapshot protobuf from Stargazer camera map and scene axis.
inline CalibrationSnapshot build_calibration_snapshot(
    uint64_t version, const std::map<std::string, camera_t>& cameras, const glm::mat4& axis) {
  CalibrationSnapshot snap;
  snap.set_version(version);
  snap.set_convention(COORDINATE_CONVENTION_RIGHT_HANDED_Y_UP_METERS);
  snap.set_default_layout(KEYPOINT_LAYOUT_COCO_WHOLEBODY_65);

  const glm::mat4 inv_axis = glm::inverse(axis);
  for (const auto& [name, src_cam] : cameras) {
    auto* cam_pb = snap.add_cameras();
    cam_pb->set_name(name);
    cam_pb->set_width(src_cam.width);
    cam_pb->set_height(src_cam.height);

    auto* intr = cam_pb->mutable_intrinsics();
    intr->mutable_focal_length()->set_x(src_cam.intrin.fx);
    intr->mutable_focal_length()->set_y(src_cam.intrin.fy);
    intr->mutable_principal_point()->set_x(src_cam.intrin.cx);
    intr->mutable_principal_point()->set_y(src_cam.intrin.cy);
    intr->mutable_image_size()->set_x(static_cast<int32_t>(src_cam.width));
    intr->mutable_image_size()->set_y(static_cast<int32_t>(src_cam.height));
    auto* dist = intr->mutable_distortion();
    dist->set_k1(src_cam.intrin.coeffs[0]);
    dist->set_k2(src_cam.intrin.coeffs[1]);
    dist->set_p1(src_cam.intrin.coeffs[2]);
    dist->set_p2(src_cam.intrin.coeffs[3]);
    dist->set_k3(src_cam.intrin.coeffs[4]);

    const glm::mat4 pose = src_cam.extrin.transform_matrix() * inv_axis;
    glm::mat3 rot;
    for (int col = 0; col < 3; ++col) {
      for (int row = 0; row < 3; ++row) {
        rot[col][row] = pose[col][row];
      }
    }
    glm::vec3 trans(pose[3][0], pose[3][1], pose[3][2]);

    const float col_norm = glm::length(rot[0]);
    if (col_norm > 1e-6f && std::abs(col_norm - 1.0f) > 1e-3f) {
      rot /= col_norm;
      trans /= col_norm;
    }

    for (int row = 0; row < 3; ++row) {
      for (int col = 0; col < 3; ++col) {
        cam_pb->add_rotation_row_major(static_cast<double>(rot[col][row]));
      }
    }
    cam_pb->mutable_translation()->set_x(static_cast<double>(trans.x));
    cam_pb->mutable_translation()->set_y(static_cast<double>(trans.y));
    cam_pb->mutable_translation()->set_z(static_cast<double>(trans.z));
  }
  return snap;
}

// Helper to build a PosePrimitiveFrame protobuf from a reconstruction_result_message.
inline PosePrimitiveFrame build_pose_primitive_frame(const reconstruction_result_message& msg) {
  const auto& res = msg.get_result();
  PosePrimitiveFrame frame;
  frame.set_frame_number(msg.get_frame_number());
  frame.set_timestamp_us(static_cast<int64_t>(std::llround(msg.get_timestamp() * 1000.0)));
  frame.set_calibration_version(res.calibration_version);
  if (res.num_keypoints == 17) {
    frame.set_layout(KEYPOINT_LAYOUT_COCO_17);
  } else if (res.num_keypoints == 133) {
    frame.set_layout(KEYPOINT_LAYOUT_COCO_WHOLEBODY_133);
  } else {
    frame.set_layout(KEYPOINT_LAYOUT_COCO_WHOLEBODY_65);
  }

  for (const auto& v : res.views) {
    auto* v_pb = frame.add_views();
    v_pb->set_camera_index(v.camera_index);
    v_pb->set_camera_name(v.name);
    v_pb->set_capture_timestamp_us(v.capture_timestamp_us);
    v_pb->set_sync_delta_ms(v.sync_delta_ms);
    v_pb->set_dropped(v.dropped);
    for (const auto& det : v.detections) {
      auto* d_pb = v_pb->add_detections();
      d_pb->mutable_bbox()->set_left(det.bbox.left);
      d_pb->mutable_bbox()->set_top(det.bbox.top);
      d_pb->mutable_bbox()->set_right(det.bbox.right);
      d_pb->mutable_bbox()->set_bottom(det.bbox.bottom);
      d_pb->mutable_bbox()->set_score(det.bbox_score);
      d_pb->set_undistorted(det.undistorted);
      d_pb->set_flip_tta_body(det.flip_tta_body);
      const size_t n_kps = det.keypoints.size();
      d_pb->mutable_keypoints_uvs()->Reserve(static_cast<int>(n_kps * 3));
      for (size_t k = 0; k < n_kps; ++k) {
        d_pb->add_keypoints_uvs(det.keypoints[k].x);
        d_pb->add_keypoints_uvs(det.keypoints[k].y);
        d_pb->add_keypoints_uvs((k < det.scores.size()) ? det.scores[k] : 0.0f);
      }
    }
  }

  auto fill_hand = [](const hand_primitive3d_t& src, HandPrimitive3D* dst) {
    dst->set_observed(src.observed);
    dst->mutable_landmarks_xyz()->Reserve(static_cast<int>(src.landmarks.size() * 3));
    for (const auto& p : src.landmarks) {
      dst->add_landmarks_xyz(p.x);
      dst->add_landmarks_xyz(p.y);
      dst->add_landmarks_xyz(p.z);
    }
    for (const float a : src.flexion_deg) dst->add_flexion_deg(a);
    for (const float c : src.digit_confidence) dst->add_digit_confidence(c);
    for (const bool inf : src.digit_inferred) dst->add_digit_inferred(inf);
    for (const bool rv : src.raw_valid) dst->add_raw_valid(rv);
  };

  for (const auto& p : res.persons) {
    auto* p_pb = frame.add_persons();
    p_pb->mutable_pelvis_center()->set_x(p.pelvis_center.x);
    p_pb->mutable_pelvis_center()->set_y(p.pelvis_center.y);
    p_pb->mutable_pelvis_center()->set_z(p.pelvis_center.z);
    p_pb->set_body_bias_applied(p.body_bias_applied);

    for (const auto& s : p.sources) {
      auto* s_pb = p_pb->add_sources();
      s_pb->set_camera_index(s.camera_index);
      s_pb->set_detection_index(s.detection_index);
      s_pb->set_chain_consistent(s.chain_consistent);
      for (const float val : s.corrected_body_uvs) {
        s_pb->add_corrected_body_uvs(val);
      }
    }

    const size_t n_kps = p.keypoints3d.size();
    p_pb->mutable_keypoints_xyzc()->Reserve(static_cast<int>(n_kps * 4));
    for (size_t k = 0; k < n_kps; ++k) {
      p_pb->add_keypoints_xyzc(p.keypoints3d[k].x);
      p_pb->add_keypoints_xyzc(p.keypoints3d[k].y);
      p_pb->add_keypoints_xyzc(p.keypoints3d[k].z);
      p_pb->add_keypoints_xyzc((k < p.keypoints_conf.size()) ? p.keypoints_conf[k] : 0.0f);
    }
    for (const uint32_t inv : p.inlier_views) p_pb->add_inlier_views(inv);
    for (const bool wp : p.weak_body_pairs) p_pb->add_weak_body_pairs(wp);

    fill_hand(p.left_hand, p_pb->mutable_left_hand());
    fill_hand(p.right_hand, p_pb->mutable_right_hand());
  }

  return frame;
}

/// @brief gRPC server node that exposes sensor data, calibration snapshots, and pose primitives
///        to external consumers such as Marionette.
/// @details Starts a gRPC service implementing the `stargazer::Sensor` protobuf service on the
///          configured address. Supports backward-compatible `SubscribeSphere` streams as well as
///          `SubscribeCalibration` and non-blocking `SubscribePosePrimitives` streams fed from
///          `reconstruction_result_message` inputs.
///
/// @par Inputs
/// - @b "sphere"          — `float3_list_message` — 3D marker positions for `SubscribeSphere`
/// - @b "pose_primitives" — `reconstruction_result_message` — 2D/3D/hand primitives + calibration
/// - @b "default"         — `float3_list_message` or `reconstruction_result_message`
///
/// @par Outputs
/// - @b "default" — `frame_message<object_message>`, `camera_image_list_message`, or
///   `inertial_list_message` received from external publishers
///
/// @par Properties
/// - `address`     (`std::string`, default `"0.0.0.0:50051"`) — gRPC server listen address
/// - `tls_enabled` (`bool`, default `false`) — enable TLS server credentials
/// - `lossless`    (`bool`, default `false`) — block instead of dropping frames when queue is full
///
/// @see grpc_server, mvpose_reconstruct_node
class grpc_server_node : public graph_node {
  std::unique_ptr<grpc_server> server;
  graph_edge_ptr output;

  std::string address;
  bool tls_enabled = false;
  bool lossless = false;
  uint64_t last_published_calib_version = 0;

 public:
  grpc_server_node()
      : graph_node(),
        server(),
        output(std::make_shared<graph_edge>(this)),
        address("0.0.0.0:50051") {
    set_output(output);
  }

  virtual std::string get_proc_name() const override { return "grpc_server"; }

  void set_address(const std::string& value) { address = value; }
  void set_tls_enabled(bool value) { tls_enabled = value; }
  void set_lossless(bool value) { lossless = value; }

  size_t get_pose_subscriber_count() const { return server ? server->pose_subscriber_count() : 0; }

  void publish_calibration(uint64_t version, const std::map<std::string, camera_t>& cameras,
                           const glm::mat4& axis) {
    if (server && !cameras.empty()) {
      server->notify_calibration(build_calibration_snapshot(version, cameras, axis));
      last_published_calib_version = version;
    }
  }

  template <typename Archive>
  void serialize(Archive& archive) {
    archive(address, tls_enabled, lossless);
  }

  virtual void initialize() override {
    server.reset(new grpc_server(address, tls_enabled));
    server->set_lossless(lossless, lossless ? 256 : 2);
    last_published_calib_version = 0;

    server->receive_se3(
        [this](const std::string& name, int64_t timestamp, const std::vector<se3>& se3_vals) {
          auto msg = std::make_shared<frame_message<object_message>>();
          auto obj_msg = object_message();
          auto se3_msg = std::make_shared<se3_list_message>();
          se3_msg->set_data(se3_vals);
          se3_msg->set_timestamp(static_cast<double>(timestamp));
          obj_msg.set_field(name, se3_msg);
          msg->set_data(obj_msg);
          msg->set_timestamp(static_cast<double>(timestamp));
          output->send(msg);
        });

    server->receive_camera_image([this](const std::string& name, int64_t timestamp,
                                        const std::vector<camera_image>& images) {
      auto msg = std::make_shared<camera_image_list_message>();
      msg->set_data(images);
      msg->set_timestamp(static_cast<double>(timestamp));
      output->send(msg);
      spdlog::info("Received camera images: name={}, timestamp={}, count={}", name, timestamp,
                   images.size());
    });

    server->receive_inertial(
        [this](const std::string& name, int64_t timestamp, const std::vector<inertial>& samples) {
          auto msg = std::make_shared<inertial_list_message>();
          msg->set_data(samples);
          msg->set_timestamp(static_cast<double>(timestamp));
          output->send(msg);
          spdlog::info("Received inertial data: name={}, timestamp={}, samples={}", name, timestamp,
                       samples.size());
        });
  }

  virtual void run() override { server->run(); }

  virtual void process(std::string input_name, graph_message_ptr message) override {
    if (!server) {
      return;
    }

    if (const auto recon_msg = std::dynamic_pointer_cast<reconstruction_result_message>(message)) {
      const auto& res = recon_msg->get_result();
      const uint64_t calib_ver = (res.calibration_version > 0) ? res.calibration_version : 1;
      if (calib_ver != last_published_calib_version && !recon_msg->get_cameras().empty()) {
        const auto snap =
            build_calibration_snapshot(calib_ver, recon_msg->get_cameras(), recon_msg->get_axis());
        server->notify_calibration(snap);
        last_published_calib_version = calib_ver;
      }
      server->notify_pose_primitives(build_pose_primitive_frame(*recon_msg));
      return;
    }

    if (const auto msg = std::dynamic_pointer_cast<float3_list_message>(message)) {
      std::vector<glm::vec3> spheres;
      spheres.reserve(msg->get_data().size());
      for (const auto& data : msg->get_data()) {
        if (std::isfinite(data.x) && std::isfinite(data.y) && std::isfinite(data.z)) {
          spheres.emplace_back(data.x, data.y, data.z);
        }
      }

      server->notify_sphere(input_name, static_cast<int64_t>(msg->get_timestamp()), spheres);
    }
  }

  virtual void stop() override {
    if (server) {
      server->stop();
    }
  }

  virtual void finalize() override { server.reset(); }
};

}  // namespace stargazer

COALSACK_REGISTER_NODE(stargazer::grpc_server_node, coalsack::graph_node)
