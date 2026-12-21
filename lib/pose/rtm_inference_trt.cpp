#include <NvInfer.h>
#include <cuda_runtime.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <opencv2/dnn.hpp>
#include <stdexcept>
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
constexpr int kSimccXLen = kPoseInputW * 2;
constexpr int kSimccYLen = kPoseInputH * 2;
constexpr int kMaxImageW = 1920;
constexpr int kMaxImageH = 1080;
constexpr std::array<float, 3> kMeanRgb = {123.675f, 116.28f, 103.53f};
constexpr std::array<float, 3> kStdRgb = {58.395f, 57.12f, 57.375f};

#define CUDA_CHECK(expr)                                                      \
  do {                                                                        \
    cudaError_t err__ = (expr);                                               \
    if (err__ != cudaSuccess) {                                               \
      throw std::runtime_error(std::string("CUDA error in ") + #expr + ": " + \
                               cudaGetErrorString(err__));                    \
    }                                                                         \
  } while (0)

class trt_logger final : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* msg) noexcept override {
    if (severity == Severity::kERROR || severity == Severity::kINTERNAL_ERROR) {
      spdlog::error("TensorRT: {}", msg);
    } else if (severity == Severity::kWARNING) {
      spdlog::warn("TensorRT: {}", msg);
    }
  }
};

std::vector<uint8_t> read_binary_file(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) {
    throw std::runtime_error("rtm_inference_trt: failed to open " + path);
  }
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(ifs),
                              std::istreambuf_iterator<char>());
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

class rtm_inference_trt final : public rtm_inference_backend {
 public:
  explicit rtm_inference_trt(const rtm_config_t& config) : config_(config) {
    const auto det_bytes = read_binary_file(config_.model_dir + "/rtmdet_m_640_raw.trt");
    const auto pose_bytes = read_binary_file(config_.model_dir + "/rtmpose_l_384x288.trt");

    runtime_ = nvinfer1::createInferRuntime(logger_);
    det_engine_ = runtime_->deserializeCudaEngine(det_bytes.data(), det_bytes.size());
    det_ctx_ = det_engine_->createExecutionContext();
    pose_engine_ = runtime_->deserializeCudaEngine(pose_bytes.data(), pose_bytes.size());
    pose_ctx_ = pose_engine_->createExecutionContext();

    CUDA_CHECK(cudaStreamCreate(&stream_));
    CUDA_CHECK(cudaMalloc(&d_det_in_, max_views_ * 3 * kDetInputH * kDetInputW * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_det_out_, max_views_ * kDetAnchors * 5 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pose_in_, max_batch_ * 3 * kPoseInputH * kPoseInputW * sizeof(float)));
    CUDA_CHECK(
        cudaMalloc(&d_simcc_x_, max_batch_ * kNumCocoWholeBody * kSimccXLen * sizeof(float)));
    CUDA_CHECK(
        cudaMalloc(&d_simcc_y_, max_batch_ * kNumCocoWholeBody * kSimccYLen * sizeof(float)));

    d_images_.resize(max_views_, nullptr);
    for (size_t i = 0; i < max_views_; ++i) {
      CUDA_CHECK(cudaMalloc(&d_images_[i], static_cast<size_t>(kMaxImageW) * kMaxImageH * 3));
    }
  }

  ~rtm_inference_trt() override {
    for (uint8_t* ptr : d_images_) {
      if (ptr) cudaFree(ptr);
    }
    if (d_det_in_) cudaFree(d_det_in_);
    if (d_det_out_) cudaFree(d_det_out_);
    if (d_pose_in_) cudaFree(d_pose_in_);
    if (d_simcc_x_) cudaFree(d_simcc_x_);
    if (d_simcc_y_) cudaFree(d_simcc_y_);
    if (stream_) cudaStreamDestroy(stream_);
    delete det_ctx_;
    delete det_engine_;
    delete pose_ctx_;
    delete pose_engine_;
    delete runtime_;
  }

  std::vector<std::vector<det_box_t>> detect(const std::vector<cv::Mat>& images) override {
    const size_t n = std::min(images.size(), max_views_);
    std::vector<std::vector<det_box_t>> results(images.size());
    if (n == 0) {
      return results;
    }

    std::vector<letterbox_params_t> lb_params(n);
    const size_t plane = 3 * kDetInputH * kDetInputW;
    for (size_t i = 0; i < n; ++i) {
      const auto& im = images[i];
      CUDA_CHECK(cudaMemcpy2DAsync(d_images_[i], static_cast<size_t>(im.cols) * 3, im.data, im.step,
                                   static_cast<size_t>(im.cols) * 3, static_cast<size_t>(im.rows),
                                   cudaMemcpyHostToDevice, stream_));
      lb_params[i] = compute_letterbox_params(im.cols, im.rows, kDetInputW, kDetInputH);
      preprocess_letterbox_gpu(d_images_[i], im.cols, im.rows, im.cols * 3, d_det_in_ + i * plane,
                               kDetInputW, kDetInputH, lb_params[i], 114, kMeanRgb, kStdRgb,
                               stream_);
    }

    det_ctx_->setInputShape("input",
                            nvinfer1::Dims4{static_cast<int>(n), 3, kDetInputH, kDetInputW});
    det_ctx_->setTensorAddress("input", d_det_in_);
    det_ctx_->setTensorAddress("raw", d_det_out_);
    det_ctx_->enqueueV3(stream_);

    std::vector<float> host_out(n * kDetAnchors * 5);
    CUDA_CHECK(cudaMemcpyAsync(host_out.data(), d_det_out_, host_out.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream_));
    CUDA_CHECK(cudaStreamSynchronize(stream_));

    const auto& grid = get_det_grid();
    for (size_t v = 0; v < n; ++v) {
      const float* raw = host_out.data() + v * kDetAnchors * 5;
      const auto& lb = lb_params[v];
      const float inv_scale = 1.0f / lb.scale;
      const float min_h =
          config_.min_box_height_1080 * (static_cast<float>(images[v].rows) / 1080.0f);
      std::vector<cv::Rect2d> nms_boxes;
      std::vector<float> nms_scores;
      for (int a = 0; a < kDetAnchors; ++a) {
        const float score = raw[a * 5 + 4];
        if (score <= config_.det_score_threshold) continue;
        const float gx = grid[a].first;
        const float gy = grid[a].second;
        nms_boxes.emplace_back(gx - raw[a * 5], gy - raw[a * 5 + 1], raw[a * 5] + raw[a * 5 + 2],
                               raw[a * 5 + 1] + raw[a * 5 + 3]);
        nms_scores.push_back(score);
      }
      std::vector<int> keep;
      cv::dnn::NMSBoxes(nms_boxes, nms_scores, config_.det_score_threshold,
                        config_.det_nms_threshold, keep);
      for (const int idx : keep) {
        const auto& b = nms_boxes[idx];
        det_box_t d;
        d.left = (static_cast<float>(b.x) - lb.pad_x) * inv_scale;
        d.top = (static_cast<float>(b.y) - lb.pad_y) * inv_scale;
        d.right = (static_cast<float>(b.x + b.width) - lb.pad_x) * inv_scale;
        d.bottom = (static_cast<float>(b.y + b.height) - lb.pad_y) * inv_scale;
        d.score = nms_scores[idx];
        if ((d.bottom - d.top) > min_h) {
          results[v].push_back(d);
          if (static_cast<int>(results[v].size()) >= config_.max_people_per_view) break;
        }
      }
    }
    return results;
  }

  std::vector<pose_prediction_t> predict_poses(
      const std::vector<cv::Mat>& images, const std::vector<camera_model_t>& cameras,
      const std::vector<pose_crop_request_t>& requests) override {
    auto run_pass = [&](bool flip_x) {
      const size_t total = requests.size();
      std::vector<std::array<cv::Point3f, kNumCocoWholeBody>> out(total);
      const std::array<float, 5> zero_dist = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      const size_t crop_elems = 3 * kPoseInputH * kPoseInputW;
      std::vector<float> hx(max_batch_ * kNumCocoWholeBody * kSimccXLen);
      std::vector<float> hy(max_batch_ * kNumCocoWholeBody * kSimccYLen);
      for (size_t offset = 0; offset < total; offset += max_batch_) {
        const size_t count = std::min(total - offset, max_batch_);
        for (size_t s = 0; s < count; ++s) {
          const auto& req = requests[offset + s];
          const auto& im = images[req.view_index];
          const auto& cam = cameras[req.view_index];
          const auto& dist = config_.undistort_crops ? cam.dist_coeffs : zero_dist;
          preprocess_undistort_crop_gpu(
              d_images_[req.view_index], im.cols, im.rows, im.cols * 3, d_pose_in_ + s * crop_elems,
              kPoseInputW, kPoseInputH, req.roi_cx, req.roi_cy, req.roi_scale,
              static_cast<float>(cam.K(0, 0)), static_cast<float>(cam.K(1, 1)),
              static_cast<float>(cam.K(0, 2)), static_cast<float>(cam.K(1, 2)), dist, flip_x,
              kMeanRgb, kStdRgb, stream_);
        }
        pose_ctx_->setInputShape(
            "input", nvinfer1::Dims4{static_cast<int>(count), 3, kPoseInputH, kPoseInputW});
        pose_ctx_->setTensorAddress("input", d_pose_in_);
        pose_ctx_->setTensorAddress("simcc_x", d_simcc_x_);
        pose_ctx_->setTensorAddress("simcc_y", d_simcc_y_);
        pose_ctx_->enqueueV3(stream_);
        CUDA_CHECK(cudaMemcpyAsync(hx.data(), d_simcc_x_,
                                   count * kNumCocoWholeBody * kSimccXLen * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaMemcpyAsync(hy.data(), d_simcc_y_,
                                   count * kNumCocoWholeBody * kSimccYLen * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream_));
        CUDA_CHECK(cudaStreamSynchronize(stream_));
        for (size_t s = 0; s < count; ++s) {
          for (int j = 0; j < kNumCocoWholeBody; ++j) {
            const float* sx = hx.data() + (s * kNumCocoWholeBody + j) * kSimccXLen;
            const float* sy = hy.data() + (s * kNumCocoWholeBody + j) * kSimccYLen;
            int ix = static_cast<int>(std::max_element(sx, sx + kSimccXLen) - sx);
            int iy = static_cast<int>(std::max_element(sy, sy + kSimccYLen) - sy);
            float x_crop = static_cast<float>(ix) * 0.5f;
            if (flip_x) x_crop = static_cast<float>(kPoseInputW - 1) - x_crop;
            out[offset + s][j] =
                cv::Point3f(x_crop, static_cast<float>(iy) * 0.5f, 0.5f * (sx[ix] + sy[iy]));
          }
        }
      }
      return out;
    };

    const auto normal = run_pass(false);
    const auto flipped = config_.flip_tta ? run_pass(true) : decltype(normal){};
    std::vector<pose_prediction_t> results(requests.size());
    for (size_t i = 0; i < requests.size(); ++i) {
      const auto& req = requests[i];
      auto merged = normal[i];
      if (config_.flip_tta && flipped.size() == requests.size()) {
        for (int k = 0; k < kNumBodyJoints; ++k) {
          const int dst = kBodyRtmIndices[k];
          const int src = kBodyRtmIndices[(k + 6) % kNumBodyJoints];
          merged[dst].x = 0.5f * (normal[i][dst].x + flipped[i][src].x);
          merged[dst].y = 0.5f * (normal[i][dst].y + flipped[i][src].y);
          merged[dst].z = 0.5f * (normal[i][dst].z + flipped[i][src].z);
        }
      }
      results[i].undistorted = config_.undistort_crops;
      results[i].flip_tta_body = config_.flip_tta;
      for (int j = 0; j < kNumCocoWholeBody; ++j) {
        results[i].keypoints[j] =
            cv::Point2f((merged[j].x - 0.5f * kPoseInputW) * req.roi_scale + req.roi_cx,
                        (merged[j].y - 0.5f * kPoseInputH) * req.roi_scale + req.roi_cy);
        results[i].scores[j] = merged[j].z;
      }
    }
    return results;
  }

 private:
  rtm_config_t config_;
  trt_logger logger_;
  nvinfer1::IRuntime* runtime_ = nullptr;
  nvinfer1::ICudaEngine* det_engine_ = nullptr;
  nvinfer1::IExecutionContext* det_ctx_ = nullptr;
  nvinfer1::ICudaEngine* pose_engine_ = nullptr;
  nvinfer1::IExecutionContext* pose_ctx_ = nullptr;
  cudaStream_t stream_ = nullptr;
  size_t max_views_ = 8;
  size_t max_batch_ = 10;
  std::vector<uint8_t*> d_images_;
  float* d_det_in_ = nullptr;
  float* d_det_out_ = nullptr;
  float* d_pose_in_ = nullptr;
  float* d_simcc_x_ = nullptr;
  float* d_simcc_y_ = nullptr;
};

}  // namespace

std::unique_ptr<rtm_inference_backend> create_rtm_inference_backend(const rtm_config_t& config) {
  return std::make_unique<rtm_inference_trt>(config);
}

}  // namespace stargazer::mvpose
