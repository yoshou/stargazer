#include <hip/hip_runtime.h>
#include <migraphx/migraphx.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <future>
#include <migraphx/migraphx.hpp>
#include <mutex>
#include <numeric>
#include <opencv2/dnn.hpp>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "preprocess.hpp"
#include "rtm_inference.hpp"

namespace stargazer::mvpose {

namespace {

constexpr int kDetInputW = 640;
constexpr int kDetInputH = 640;
constexpr int kDetAnchors = 8400;
constexpr int kPoseInputW = 288;
constexpr int kPoseInputH = 384;
constexpr int kSimccXLen = kPoseInputW * 2;  // 576
constexpr int kSimccYLen = kPoseInputH * 2;  // 768
constexpr int kBackboneFeatC = 133;
constexpr int kBackboneFeatH = 12;
constexpr int kBackboneFeatW = 9;
constexpr int kMaxImageW = 1920;
constexpr int kMaxImageH = 1080;

// ImageNet RGB mean/std in [0, 255] scale (matches detector.py BGR mean/std + flip(-1)).
constexpr std::array<float, 3> kMeanRgb = {123.675f, 116.28f, 103.53f};
constexpr std::array<float, 3> kStdRgb = {58.395f, 57.12f, 57.375f};

#define HIP_CHECK(expr)                                                      \
  do {                                                                       \
    hipError_t err__ = (expr);                                               \
    if (err__ != hipSuccess) {                                               \
      throw std::runtime_error(std::string("HIP error in ") + #expr + ": " + \
                               hipGetErrorString(err__));                    \
    }                                                                        \
  } while (0)

std::string resolve_model_path(const std::string& model_dir, const std::string& filename) {
  namespace fs = std::filesystem;
  std::vector<fs::path> candidates = {
      fs::path(model_dir) / filename,
      fs::path("models/mvpose") / filename,
      fs::path("../models/mvpose") / filename,
      fs::path("../../models/mvpose") / filename,
  };
  for (const auto& p : candidates) {
    if (fs::exists(p)) {
      return p.string();
    }
  }
  return (fs::path(model_dir) / filename).string();
}

const std::vector<std::pair<float, float>>& get_det_grid() {
  static const std::vector<std::pair<float, float>> grid = [] {
    std::vector<std::pair<float, float>> g;
    g.reserve(kDetAnchors);
    for (const int stride : {8, 16, 32}) {
      const int n = kDetInputW / stride;
      for (int y = 0; y < n; ++y) {
        for (int x = 0; x < n; ++x) {
          g.emplace_back(static_cast<float>(x * stride), static_cast<float>(y * stride));
        }
      }
    }
    return g;
  }();
  return grid;
}

struct mgx_program_bundle_t {
  migraphx::program prog;
  std::string input_name;
  std::vector<size_t> input_dims;
  std::vector<std::string> output_param_names;
  std::vector<std::vector<size_t>> output_dims;

  void load(const std::string& path) {
    spdlog::info("rtm_inference_mgx: loading {}", path);
    prog = migraphx::load(path.c_str());
    auto param_shapes = prog.get_parameter_shapes();
    auto names = param_shapes.names();

    std::vector<std::pair<std::string, std::vector<size_t>>> out_params;
    for (const auto& name : names) {
      std::string s(name);
      auto shape = param_shapes[name];
      auto lengths = shape.lengths();
      std::vector<size_t> dims(lengths.begin(), lengths.end());
      if (s.find("#output") != std::string::npos) {
        out_params.emplace_back(s, std::move(dims));
      } else {
        input_name = s;
        input_dims = std::move(dims);
      }
    }
    // Ensure deterministic output order: #output_0, #output_1, ...
    std::sort(out_params.begin(), out_params.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    output_param_names.clear();
    output_dims.clear();
    for (auto& [k, d] : out_params) {
      output_param_names.push_back(std::move(k));
      output_dims.push_back(std::move(d));
    }
  }
};

// Per-GPU RTMPose runner holding backbone + FP32 head programs, HIP stream, and reusable buffers.
class mgx_pose_runner {
 public:
  mgx_pose_runner(int device_id, const std::string& model_dir, size_t max_views)
      : device_id_(device_id), max_views_(max_views) {
    HIP_CHECK(hipSetDevice(device_id_));
    HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));

    for (const size_t b : {size_t{5}, size_t{10}}) {
      const auto bb_path =
          resolve_model_path(model_dir, "rtmpose_l_backbone_fp16_b" + std::to_string(b) + ".mxr");
      const auto hd_path =
          resolve_model_path(model_dir, "rtmpose_l_head_fp32_b" + std::to_string(b) + ".mxr");
      if (std::filesystem::exists(bb_path) && std::filesystem::exists(hd_path)) {
        mgx_program_bundle_t bb;
        bb.load(bb_path);
        mgx_program_bundle_t hd;
        hd.load(hd_path);
        backbones_[b] = std::move(bb);
        heads_[b] = std::move(hd);
        max_batch_ = std::max(max_batch_, b);
      }
    }
    if (backbones_.empty()) {
      throw std::runtime_error("rtm_inference_mgx: no RTMPose .mxr models found in " + model_dir);
    }

    const size_t img_bytes = static_cast<size_t>(kMaxImageW) * kMaxImageH * 3;
    d_images_.resize(max_views_, nullptr);
    for (size_t i = 0; i < max_views_; ++i) {
      HIP_CHECK(hipMalloc(&d_images_[i], img_bytes));
    }

    const size_t in_elems = max_batch_ * 3 * kPoseInputH * kPoseInputW;
    const size_t feat_elems = max_batch_ * kBackboneFeatC * kBackboneFeatH * kBackboneFeatW;
    const size_t simcc_x_elems = max_batch_ * kNumCocoWholeBody * kSimccXLen;
    const size_t simcc_y_elems = max_batch_ * kNumCocoWholeBody * kSimccYLen;
    const size_t decoded_elems = max_batch_ * kNumCocoWholeBody * 3;

    HIP_CHECK(hipMalloc(&d_input_, in_elems * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_feat_, feat_elems * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_simcc_x_, simcc_x_elems * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_simcc_y_, simcc_y_elems * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_decoded_, decoded_elems * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_decoded_, decoded_elems * sizeof(float)));
  }

  ~mgx_pose_runner() {
    if (hipSetDevice(device_id_) == hipSuccess) {
      for (uint8_t* ptr : d_images_) {
        if (ptr) (void)hipFree(ptr);
      }
      if (d_input_) (void)hipFree(d_input_);
      if (d_feat_) (void)hipFree(d_feat_);
      if (d_simcc_x_) (void)hipFree(d_simcc_x_);
      if (d_simcc_y_) (void)hipFree(d_simcc_y_);
      if (d_decoded_) (void)hipFree(d_decoded_);
      if (h_decoded_) (void)hipHostFree(h_decoded_);
      if (stream_) (void)hipStreamDestroy(stream_);
    }
  }

  void ensure_image_slots(size_t count) {
    if (count <= d_images_.size()) {
      return;
    }
    HIP_CHECK(hipSetDevice(device_id_));
    const size_t img_bytes = static_cast<size_t>(kMaxImageW) * kMaxImageH * 3;
    const size_t prev = d_images_.size();
    d_images_.resize(count, nullptr);
    for (size_t i = prev; i < count; ++i) {
      HIP_CHECK(hipMalloc(&d_images_[i], img_bytes));
    }
  }

  // Upload images to device memory if not already cached by a preceding detect() call.
  void upload_images(const std::vector<cv::Mat>& images) {
    HIP_CHECK(hipSetDevice(device_id_));
    ensure_image_slots(images.size());
    image_dims_.resize(images.size());
    uploaded_ptrs_.resize(images.size(), nullptr);
    for (size_t i = 0; i < images.size(); ++i) {
      const auto& im = images[i];
      if (im.empty()) {
        image_dims_[i] = {0, 0};
        uploaded_ptrs_[i] = nullptr;
        continue;
      }
      if (im.cols > kMaxImageW || im.rows > kMaxImageH || im.type() != CV_8UC3) {
        throw std::runtime_error("rtm_inference_mgx: unsupported image format or size > 1920x1080");
      }
      if (uploaded_ptrs_[i] == im.data && image_dims_[i].first == im.cols &&
          image_dims_[i].second == im.rows) {
        continue;
      }
      image_dims_[i] = {im.cols, im.rows};
      uploaded_ptrs_[i] = im.data;
      HIP_CHECK(hipMemcpy2DAsync(d_images_[i], static_cast<size_t>(im.cols) * 3, im.data, im.step,
                                 static_cast<size_t>(im.cols) * 3, static_cast<size_t>(im.rows),
                                 hipMemcpyHostToDevice, stream_));
    }
  }

  void invalidate_upload_cache() {
    std::fill(uploaded_ptrs_.begin(), uploaded_ptrs_.end(), nullptr);
  }

  // Raw crop-space predictions [req][133] = (x_crop, y_crop, score).
  std::vector<std::array<cv::Point3f, kNumCocoWholeBody>> run(
      const std::vector<camera_model_t>& cameras, const std::vector<pose_crop_request_t>& requests,
      bool undistort_crops, bool flip_x) {
    HIP_CHECK(hipSetDevice(device_id_));
    const size_t total = requests.size();
    std::vector<std::array<cv::Point3f, kNumCocoWholeBody>> out(total);
    if (total == 0) {
      return out;
    }

    const std::array<float, 5> zero_dist = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const size_t crop_elems = 3 * kPoseInputH * kPoseInputW;

    size_t offset = 0;
    while (offset < total) {
      const size_t remaining = total - offset;
      size_t batch = 5;
      if (remaining > 5 && backbones_.count(10)) {
        batch = 10;
      } else if (!backbones_.count(5)) {
        batch = backbones_.begin()->first;
      }
      const size_t count = std::min(remaining, batch);

      for (size_t slot = 0; slot < batch; ++slot) {
        const auto& req = requests[offset + std::min(slot, count - 1)];
        const size_t v = req.view_index;
        const int w = image_dims_[v].first;
        const int h = image_dims_[v].second;
        const auto& cam = cameras[v];
        const auto& dist = undistort_crops ? cam.dist_coeffs : zero_dist;
        preprocess_undistort_crop_gpu(
            d_images_[v], w, h, w * 3, d_input_ + slot * crop_elems, kPoseInputW, kPoseInputH,
            req.roi_cx, req.roi_cy, req.roi_scale, static_cast<float>(cam.K(0, 0)),
            static_cast<float>(cam.K(1, 1)), static_cast<float>(cam.K(0, 2)),
            static_cast<float>(cam.K(1, 2)), dist, flip_x, kMeanRgb, kStdRgb, stream_);
      }

      auto& bb = backbones_.at(batch);
      auto& hd = heads_.at(batch);

      {
        migraphx::program_parameters params;
        migraphx::shape in_shape{migraphx_shape_float_type, bb.input_dims};
        params.add(bb.input_name.c_str(), migraphx::argument(in_shape, d_input_));
        migraphx::shape out_shape{migraphx_shape_float_type, bb.output_dims[0]};
        params.add(bb.output_param_names[0].c_str(), migraphx::argument(out_shape, d_feat_));
        bb.prog.run_async(params, stream_);
      }
      {
        migraphx::program_parameters params;
        migraphx::shape in_shape{migraphx_shape_float_type, hd.input_dims};
        params.add(hd.input_name.c_str(), migraphx::argument(in_shape, d_feat_));
        migraphx::shape out_x_shape{migraphx_shape_float_type, hd.output_dims[0]};
        migraphx::shape out_y_shape{migraphx_shape_float_type, hd.output_dims[1]};
        params.add(hd.output_param_names[0].c_str(), migraphx::argument(out_x_shape, d_simcc_x_));
        params.add(hd.output_param_names[1].c_str(), migraphx::argument(out_y_shape, d_simcc_y_));
        hd.prog.run_async(params, stream_);
      }

      decode_simcc_gpu(d_simcc_x_, d_simcc_y_, d_decoded_, static_cast<int>(count),
                       kNumCocoWholeBody, kSimccXLen, kSimccYLen, flip_x, stream_);
      const size_t dec_elems = count * kNumCocoWholeBody * 3;
      HIP_CHECK(hipMemcpyAsync(h_decoded_, d_decoded_, dec_elems * sizeof(float),
                               hipMemcpyDeviceToHost, stream_));
      HIP_CHECK(hipStreamSynchronize(stream_));

      for (size_t s = 0; s < count; ++s) {
        auto& pts = out[offset + s];
        const float* base = h_decoded_ + s * kNumCocoWholeBody * 3;
        for (int j = 0; j < kNumCocoWholeBody; ++j) {
          pts[j] = cv::Point3f(base[j * 3 + 0], base[j * 3 + 1], base[j * 3 + 2]);
        }
      }

      offset += count;
    }

    return out;
  }

  uint8_t* device_image(size_t idx) const { return d_images_[idx]; }
  hipStream_t stream() const { return stream_; }

 private:
  int device_id_ = 0;
  size_t max_views_ = 5;
  size_t max_batch_ = 0;
  hipStream_t stream_ = nullptr;
  std::unordered_map<size_t, mgx_program_bundle_t> backbones_;
  std::unordered_map<size_t, mgx_program_bundle_t> heads_;
  std::vector<uint8_t*> d_images_;
  std::vector<std::pair<int, int>> image_dims_;
  std::vector<const uint8_t*> uploaded_ptrs_;
  float* d_input_ = nullptr;
  float* d_feat_ = nullptr;
  float* d_simcc_x_ = nullptr;
  float* d_simcc_y_ = nullptr;
  float* d_decoded_ = nullptr;
  float* h_decoded_ = nullptr;
};

// Persistent single-thread worker bound to a dedicated GPU to avoid per-frame thread/HIP TLS init.
class single_worker_pool {
 public:
  single_worker_pool() {
    worker_ = std::thread([this]() {
      while (true) {
        std::function<void()> task;
        {
          std::unique_lock<std::mutex> lock(mtx_);
          cv_.wait(lock, [this]() { return stop_ || static_cast<bool>(task_); });
          if (stop_ && !task_) {
            break;
          }
          task = std::move(task_);
          task_ = nullptr;
        }
        task();
      }
    });
  }

  ~single_worker_pool() {
    {
      std::lock_guard<std::mutex> lock(mtx_);
      stop_ = true;
    }
    cv_.notify_one();
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  template <typename Fn>
  auto submit(Fn&& fn) -> std::future<decltype(fn())> {
    using ret_t = decltype(fn());
    auto prom = std::make_shared<std::promise<ret_t>>();
    auto fut = prom->get_future();
    {
      std::lock_guard<std::mutex> lock(mtx_);
      task_ = [prom, f = std::forward<Fn>(fn)]() mutable {
        try {
          if constexpr (std::is_void_v<ret_t>) {
            f();
            prom->set_value();
          } else {
            prom->set_value(f());
          }
        } catch (...) {
          prom->set_exception(std::current_exception());
        }
      };
    }
    cv_.notify_one();
    return fut;
  }

 private:
  std::mutex mtx_;
  std::condition_variable cv_;
  std::function<void()> task_;
  bool stop_ = false;
  std::thread worker_;
};

class rtm_inference_mgx final : public rtm_inference_backend {
 public:
  explicit rtm_inference_mgx(const rtm_config_t& config) : config_(config) {
    int device_count = 0;
    HIP_CHECK(hipGetDeviceCount(&device_count));
    if (device_count <= 0) {
      throw std::runtime_error("rtm_inference_mgx: no ROCm HIP devices detected");
    }

    HIP_CHECK(hipSetDevice(0));

    // Load RTMDet-M compiled model (preferring configured precision with fallback).
    const std::string primary_det =
        config_.use_fp16_det ? "rtmdet_m_640_raw_fp16_b5.mxr" : "rtmdet_m_640_raw_fp32_b5.mxr";
    const std::string fallback_det =
        config_.use_fp16_det ? "rtmdet_m_640_raw_fp32_b5.mxr" : "rtmdet_m_640_raw_fp16_b5.mxr";
    std::string det_path = resolve_model_path(config_.model_dir, primary_det);
    if (!std::filesystem::exists(det_path)) {
      det_path = resolve_model_path(config_.model_dir, fallback_det);
    }
    det_prog_.load(det_path);
    det_batch_ = det_prog_.input_dims[0];

    const size_t det_in_elems = det_batch_ * 3 * kDetInputH * kDetInputW;
    const size_t det_out_elems = det_batch_ * kDetAnchors * 5;
    HIP_CHECK(hipMalloc(&d_det_input_, det_in_elems * sizeof(float)));
    HIP_CHECK(hipMalloc(&d_det_output_, det_out_elems * sizeof(float)));
    HIP_CHECK(hipHostMalloc(&h_det_output_, det_out_elems * sizeof(float)));

    pose_gpu0_ = std::make_unique<mgx_pose_runner>(0, config_.model_dir, 8);
    if (config_.flip_tta && device_count >= 2) {
      pose_gpu1_ = std::make_unique<mgx_pose_runner>(1, config_.model_dir, 8);
      gpu1_pool_ = std::make_unique<single_worker_pool>();
      spdlog::info("rtm_inference_mgx: enabled dual-GPU parallel Flip TTA (GPU 0 + GPU 1)");
    } else if (config_.flip_tta) {
      spdlog::info("rtm_inference_mgx: single-GPU mode; Flip TTA runs sequentially on GPU 0");
    }
  }

  ~rtm_inference_mgx() override {
    gpu1_pool_.reset();
    if (hipSetDevice(0) == hipSuccess) {
      if (d_det_input_) (void)hipFree(d_det_input_);
      if (d_det_output_) (void)hipFree(d_det_output_);
      if (h_det_output_) (void)hipHostFree(h_det_output_);
    }
  }

  std::vector<std::vector<det_box_t>> detect(const std::vector<cv::Mat>& images) override {
    const size_t num_views = images.size();
    std::vector<std::vector<det_box_t>> results(num_views);
    if (num_views == 0) {
      return results;
    }

    HIP_CHECK(hipSetDevice(0));
    pose_gpu0_->invalidate_upload_cache();
    pose_gpu0_->upload_images(images);
    hipStream_t stream = pose_gpu0_->stream();

    // Overlap uploading raw images to GPU 1 while GPU 0 executes RTMDet.
    std::future<void> gpu1_upload;
    if (config_.flip_tta && pose_gpu1_ && gpu1_pool_) {
      gpu1_upload = gpu1_pool_->submit([this, &images]() {
        pose_gpu1_->invalidate_upload_cache();
        pose_gpu1_->upload_images(images);
      });
    }

    const size_t det_plane_elems = 3 * kDetInputH * kDetInputW;
    const auto& grid = get_det_grid();

    size_t offset = 0;
    while (offset < num_views) {
      const size_t count = std::min(num_views - offset, det_batch_);
      std::vector<letterbox_params_t> lb_params(count);

      for (size_t slot = 0; slot < det_batch_; ++slot) {
        const size_t v = offset + std::min(slot, count - 1);
        const auto& im = images[v];
        if (im.empty()) {
          HIP_CHECK(hipMemsetAsync(d_det_input_ + slot * det_plane_elems, 0,
                                   det_plane_elems * sizeof(float), stream));
          continue;
        }
        const auto lb = compute_letterbox_params(im.cols, im.rows, kDetInputW, kDetInputH);
        if (slot < count) {
          lb_params[slot] = lb;
        }
        preprocess_letterbox_gpu(pose_gpu0_->device_image(v), im.cols, im.rows, im.cols * 3,
                                 d_det_input_ + slot * det_plane_elems, kDetInputW, kDetInputH, lb,
                                 114, kMeanRgb, kStdRgb, stream);
      }

      migraphx::program_parameters params;
      migraphx::shape in_shape{migraphx_shape_float_type, det_prog_.input_dims};
      params.add(det_prog_.input_name.c_str(), migraphx::argument(in_shape, d_det_input_));
      migraphx::shape out_shape{migraphx_shape_float_type, det_prog_.output_dims[0]};
      params.add(det_prog_.output_param_names[0].c_str(),
                 migraphx::argument(out_shape, d_det_output_));
      det_prog_.prog.run_async(params, stream);

      const size_t copy_elems = count * kDetAnchors * 5;
      HIP_CHECK(hipMemcpyAsync(h_det_output_, d_det_output_, copy_elems * sizeof(float),
                               hipMemcpyDeviceToHost, stream));
      HIP_CHECK(hipStreamSynchronize(stream));

      for (size_t s = 0; s < count; ++s) {
        const size_t v = offset + s;
        if (images[v].empty() || lb_params[s].scale <= 0.0f) {
          continue;
        }
        const float* raw = h_det_output_ + s * kDetAnchors * 5;
        const auto& lb = lb_params[s];
        const float inv_scale = 1.0f / lb.scale;
        const float min_h =
            config_.min_box_height_1080 * (static_cast<float>(images[v].rows) / 1080.0f);

        std::vector<cv::Rect2d> nms_boxes;
        std::vector<float> nms_scores;
        nms_boxes.reserve(64);
        nms_scores.reserve(64);

        for (int a = 0; a < kDetAnchors; ++a) {
          const float score = raw[a * 5 + 4];
          if (score <= config_.det_score_threshold) {
            continue;
          }
          const float l = raw[a * 5 + 0];
          const float t = raw[a * 5 + 1];
          const float r = raw[a * 5 + 2];
          const float b = raw[a * 5 + 3];
          const float gx = grid[a].first;
          const float gy = grid[a].second;
          const double x1 = static_cast<double>(gx - l);
          const double y1 = static_cast<double>(gy - t);
          const double w = static_cast<double>(l + r);
          const double h = static_cast<double>(t + b);
          nms_boxes.emplace_back(x1, y1, w, h);
          nms_scores.push_back(score);
        }

        if (nms_boxes.empty()) {
          continue;
        }

        std::vector<int> keep;
        cv::dnn::NMSBoxes(nms_boxes, nms_scores, config_.det_score_threshold,
                          config_.det_nms_threshold, keep);

        auto& view_boxes = results[v];
        for (const int idx : keep) {
          const auto& box = nms_boxes[idx];
          const float left = (static_cast<float>(box.x) - static_cast<float>(lb.pad_x)) * inv_scale;
          const float top = (static_cast<float>(box.y) - static_cast<float>(lb.pad_y)) * inv_scale;
          const float right =
              (static_cast<float>(box.x + box.width) - static_cast<float>(lb.pad_x)) * inv_scale;
          const float bottom =
              (static_cast<float>(box.y + box.height) - static_cast<float>(lb.pad_y)) * inv_scale;
          if ((bottom - top) > min_h) {
            det_box_t d;
            d.left = left;
            d.top = top;
            d.right = right;
            d.bottom = bottom;
            d.score = nms_scores[idx];
            view_boxes.push_back(d);
            if (static_cast<int>(view_boxes.size()) >= config_.max_people_per_view) {
              break;
            }
          }
        }
      }

      offset += count;
    }

    if (gpu1_upload.valid()) {
      gpu1_upload.get();
    }
    return results;
  }

  std::vector<pose_prediction_t> predict_poses(
      const std::vector<cv::Mat>& images, const std::vector<camera_model_t>& cameras,
      const std::vector<pose_crop_request_t>& requests) override {
    const size_t total = requests.size();
    std::vector<pose_prediction_t> results(total);
    if (total == 0) {
      return results;
    }

    std::vector<std::array<cv::Point3f, kNumCocoWholeBody>> normal_raw;
    std::vector<std::array<cv::Point3f, kNumCocoWholeBody>> flip_raw;

    if (config_.flip_tta && pose_gpu1_ && gpu1_pool_) {
      auto fut = gpu1_pool_->submit([&]() {
        pose_gpu1_->upload_images(images);
        return pose_gpu1_->run(cameras, requests, config_.undistort_crops, true);
      });
      pose_gpu0_->upload_images(images);
      normal_raw = pose_gpu0_->run(cameras, requests, config_.undistort_crops, false);
      flip_raw = fut.get();
    } else {
      pose_gpu0_->upload_images(images);
      normal_raw = pose_gpu0_->run(cameras, requests, config_.undistort_crops, false);
      if (config_.flip_tta) {
        flip_raw = pose_gpu0_->run(cameras, requests, config_.undistort_crops, true);
      }
    }

    const bool has_flip = config_.flip_tta && (flip_raw.size() == total);
    for (size_t i = 0; i < total; ++i) {
      const auto& req = requests[i];
      auto& pred = results[i];
      pred.undistorted = config_.undistort_crops;
      pred.flip_tta_body = has_flip;

      std::array<cv::Point3f, kNumCocoWholeBody> merged = normal_raw[i];
      if (has_flip) {
        // Mirror augmentation is averaged only on the 12 RTM body joints with left/right swap.
        for (int k = 0; k < kNumBodyJoints; ++k) {
          const int dst_joint = kBodyRtmIndices[k];
          const int src_joint = kBodyRtmIndices[(k + 6) % kNumBodyJoints];
          merged[dst_joint].x = 0.5f * (normal_raw[i][dst_joint].x + flip_raw[i][src_joint].x);
          merged[dst_joint].y = 0.5f * (normal_raw[i][dst_joint].y + flip_raw[i][src_joint].y);
          merged[dst_joint].z = 0.5f * (normal_raw[i][dst_joint].z + flip_raw[i][src_joint].z);
        }
      }

      for (int j = 0; j < kNumCocoWholeBody; ++j) {
        const float u = (merged[j].x - 0.5f * kPoseInputW) * req.roi_scale + req.roi_cx;
        const float v = (merged[j].y - 0.5f * kPoseInputH) * req.roi_scale + req.roi_cy;
        pred.keypoints[j] = cv::Point2f(u, v);
        pred.scores[j] = merged[j].z;
      }
    }

    return results;
  }

 private:
  rtm_config_t config_;
  mgx_program_bundle_t det_prog_;
  size_t det_batch_ = 5;
  float* d_det_input_ = nullptr;
  float* d_det_output_ = nullptr;
  float* h_det_output_ = nullptr;
  std::unique_ptr<mgx_pose_runner> pose_gpu0_;
  std::unique_ptr<mgx_pose_runner> pose_gpu1_;
  std::unique_ptr<single_worker_pool> gpu1_pool_;
};

}  // namespace

std::unique_ptr<rtm_inference_backend> create_rtm_inference_backend(const rtm_config_t& config) {
  return std::make_unique<rtm_inference_mgx>(config);
}

}  // namespace stargazer::mvpose
