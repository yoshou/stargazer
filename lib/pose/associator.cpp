#include "associator.hpp"

#include <onnxruntime_cxx_api.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#ifdef USE_MIGRAPHX
#include <hip/hip_runtime.h>

#include <migraphx/migraphx.hpp>
#endif

namespace stargazer::mvpose {
namespace {
constexpr int kWidth = 128, kHeight = 256, kDim = 2048, kBatch = 5;
}  // namespace

Eigen::MatrixXf pairwise_affinity(const Eigen::MatrixXf& features) {
  if (features.cols() < 2 || features.rows() == 0 || !features.allFinite()) return {};
  // Squared Euclidean distances, including the diagonal, as in CamStyle/feature_extract.py.
  Eigen::MatrixXf d = Eigen::MatrixXf::Zero(features.cols(), features.cols());
  for (Eigen::Index i = 0; i < features.cols(); ++i) {
    for (Eigen::Index j = 0; j < i; ++j) {
      d(i, j) = d(j, i) = (features.col(i) - features.col(j)).squaredNorm();
    }
  }
  d.array() -= d.mean();
  const float sigma = std::sqrt(d.squaredNorm() / (d.size() - 1));
  if (!std::isfinite(sigma) || sigma <= std::numeric_limits<float>::epsilon()) return {};
  return (1.f + (5.f * d.array() / sigma).exp()).inverse();
}

struct associator::encoder {
#ifdef USE_MIGRAPHX
  std::unique_ptr<migraphx::program> gpu;
  int device;
  void select_device() const {
    if (hipSetDevice(device) != hipSuccess)
      throw std::runtime_error("MVPose: invalid associator GPU");
  }
#endif
  Ort::Session ort{nullptr};

  encoder(const std::filesystem::path& dir, int device_id) {
    const auto onnx = dir / "associator.onnx";
#ifdef USE_MIGRAPHX
    const auto binary = dir / "associator_fp16_b5.mxr";
    if (std::filesystem::exists(binary) &&
        std::filesystem::last_write_time(binary) >= std::filesystem::last_write_time(onnx)) {
      device = device_id;
      select_device();
      gpu = std::make_unique<migraphx::program>(migraphx::load(binary.c_str()));
      const auto params = gpu->get_parameter_shapes();
      const auto outputs = gpu->get_output_shapes();
      // Host I/O requires a graph compiled with --enable-offload-copy.
      if (params.size() != 1 || std::string(params.names().front()) != "input" ||
          params["input"].type() != migraphx_shape_float_type ||
          params["input"].lengths() != std::vector<size_t>{kBatch, 3, kHeight, kWidth} ||
          outputs.size() != 1 || outputs[0].type() != migraphx_shape_float_type ||
          outputs[0].lengths() != std::vector<size_t>{kBatch, kDim})
        throw std::runtime_error("Incompatible MVPose associator model: " + binary.string());
      spdlog::info("MVPose associator: {}", binary.string());
      return;
    }
#endif
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "mvpose");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(4);
    options.AddConfigEntry("session.intra_op.allow_spinning", "0");
#ifdef USE_CUDA
    OrtCUDAProviderOptions cuda{};
    cuda.device_id = device_id;
    options.AppendExecutionProvider_CUDA(cuda);
#endif
    spdlog::info("MVPose associator: ONNX Runtime {}", onnx.string());
    ort = Ort::Session(env, onnx.c_str(), options);
  }

  void encode(cv::Mat& input, int count, float* dst) {
#ifdef USE_MIGRAPHX
    if (gpu) {
      select_device();
      migraphx::program_parameters params;
      params.add("input", migraphx::argument(gpu->get_parameter_shapes()["input"], input.data));
      auto result = gpu->eval(params);
      std::memcpy(dst, result[0].data(), count * kDim * sizeof(float));
      return;
    }
#endif
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    const int64_t xshape[] = {count, 3, kHeight, kWidth}, yshape[] = {count, kDim};
    auto x = Ort::Value::CreateTensor<float>(mem, input.ptr<float>(), input.total(), xshape, 4);
    auto y = Ort::Value::CreateTensor<float>(mem, dst, count * kDim, yshape, 2);
    const char *in = "input", *out = "output";
    ort.Run(Ort::RunOptions{nullptr}, &in, &x, 1, &out, &y, 1);
  }
};

associator::associator(const std::string& dir, int device)
    : model_(std::make_unique<encoder>(dir, device)) {}
associator::~associator() = default;

Eigen::MatrixXf associator::affinity(const std::vector<cv::Mat>& crops) {
  if (crops.size() < 2) return {};
  Eigen::MatrixXf features(kDim, crops.size());
  for (size_t start = 0; start < crops.size(); start += kBatch) {
    const int n = static_cast<int>(std::min<size_t>(kBatch, crops.size() - start));
    std::vector<cv::Mat> resized(kBatch);
    for (int i = 0; i < n; ++i) {
      const auto& crop = crops[start + i];
      if (crop.empty() || crop.type() != CV_8UC3) return {};
      cv::resize(crop, resized[i], cv::Size(kWidth, kHeight), 0, 0, cv::INTER_CUBIC);
    }
    // The fixed MIGraphX batch may need padding. Only the first n outputs are retained.
    for (int i = n; i < kBatch; ++i) resized[i] = resized[n - 1];
    cv::dnn::Image2BlobParams params;
    params.swapRB = true;
    params.mean = cv::Scalar(123.675, 116.28, 103.53);
    params.scalefactor = cv::Scalar(1. / 58.395, 1. / 57.12, 1. / 57.375);
    auto input = cv::dnn::blobFromImagesWithParams(resized, params);
    model_->encode(input, n, features.col(start).data());
  }
  return pairwise_affinity(features);
}
}  // namespace stargazer::mvpose
