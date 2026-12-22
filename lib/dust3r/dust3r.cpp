#include "dust3r.hpp"

#include <onnxruntime_cxx_api.h>
#include <spdlog/spdlog.h>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <unordered_map>

namespace stargazer::dust3r {

std::vector<float> preprocess_image(const cv::Mat& bgr, const camera_intrin_t& intrin) {
  cv::Mat K = (cv::Mat_<double>(3, 3) << intrin.fx, 0.0, intrin.cx, 0.0, intrin.fy, intrin.cy, 0.0,
               0.0, 1.0);
  cv::Mat dist_coeffs(1, 5, CV_64F);
  for (int i = 0; i < 5; ++i) dist_coeffs.at<double>(0, i) = static_cast<double>(intrin.coeffs[i]);

  cv::Mat new_K = cv::getOptimalNewCameraMatrix(K, dist_coeffs, bgr.size(), 0.0);

  cv::Mat undistorted;
  cv::undistort(bgr, undistorted, K, dist_coeffs, new_K);

  cv::Mat resized;
  cv::resize(undistorted, resized, cv::Size(ONNX_W, ONNX_H), 0, 0, cv::INTER_AREA);

  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

  if (!rgb.isContinuous()) rgb = rgb.clone();

  const int pixels = ONNX_H * ONNX_W;
  std::vector<float> nchw(3 * pixels);
  const uint8_t* src = rgb.data;
  for (int c = 0; c < 3; ++c) {
    float* dst = nchw.data() + c * pixels;
    for (int i = 0; i < pixels; ++i) {
      dst[i] = (static_cast<float>(src[i * 3 + c]) / 255.0f - 0.5f) / 0.5f;
    }
  }
  return nchw;
}

std::vector<float> preprocess_image(const cv::Mat& bgr) {
  cv::Mat resized;
  cv::resize(bgr, resized, cv::Size(ONNX_W, ONNX_H), 0, 0, cv::INTER_AREA);

  cv::Mat rgb;
  cv::cvtColor(resized, rgb, cv::COLOR_BGR2RGB);

  if (!rgb.isContinuous()) rgb = rgb.clone();

  const int pixels = ONNX_H * ONNX_W;
  std::vector<float> nchw(3 * pixels);
  const uint8_t* src = rgb.data;
  for (int c = 0; c < 3; ++c) {
    float* dst = nchw.data() + c * pixels;
    for (int i = 0; i < pixels; ++i) {
      dst[i] = (static_cast<float>(src[i * 3 + c]) / 255.0f - 0.5f) / 0.5f;
    }
  }
  return nchw;
}

struct dust3r_inference::impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING};
  Ort::Session session{nullptr};

  static Ort::SessionOptions session_options() {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(4);
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_EXTENDED);
    return options;
  }

#if !defined(USE_CUDA)
  static std::string model_cache_dir() {
    // MIGraphX keys compiled models by graph, device architecture and input shapes.
    std::filesystem::path path;
    if (const char* cache = std::getenv("XDG_CACHE_HOME"); cache && *cache) {
      path = cache;
    } else if (const char* home = std::getenv("HOME"); home && *home) {
      path = std::filesystem::path(home) / ".cache";
    } else {
      return {};
    }
    path /= "stargazer/migraphx";
    std::error_code error;
    std::filesystem::create_directories(path, error);
    return error ? std::string{} : path.string();
  }
#endif

  explicit impl(const std::string& model_path) {
    try {
      auto options = session_options();
#if defined(USE_CUDA)
      OrtCUDAProviderOptions cuda_options{};
      cuda_options.device_id = 0;
      cuda_options.arena_extend_strategy = 1;
      cuda_options.gpu_mem_limit = 4ULL * 1024 * 1024 * 1024;
      cuda_options.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchExhaustive;
      cuda_options.do_copy_in_default_stream = 1;
      options.AppendExecutionProvider_CUDA(cuda_options);
#else
      // The legacy options struct in ORT 1.23 serializes the empty cache path as two quotes.
      std::unordered_map<std::string, std::string> mgx{
          {"device_id", "0"},
          {"migraphx_arena_extend_strategy", "kSameAsRequested"},
          {"migraphx_mem_limit", std::to_string(4ULL * 1024 * 1024 * 1024)}};
      if (auto cache = model_cache_dir(); !cache.empty()) {
        mgx.emplace("migraphx_model_cache_dir", cache);
      }
      options.AppendExecutionProvider("MIGraphX", mgx);
#endif
      session = Ort::Session(env, model_path.c_str(), options);
      spdlog::info("DUSt3R: GPU session initialized");
    } catch (const Ort::Exception& e) {
      // Session creation can fail even if the provider registered successfully.
      spdlog::warn("DUSt3R: GPU initialization failed, retrying on CPU: {}", e.what());
      session = Ort::Session(env, model_path.c_str(), session_options());
      spdlog::info("DUSt3R: CPU session initialized");
    }
  }

  inference_result run(const std::vector<float>& img1_nchw, const std::vector<float>& img2_nchw) {
    constexpr size_t pixels = ONNX_H * ONNX_W;
    if (img1_nchw.size() != 3 * pixels || img2_nchw.size() != 3 * pixels) {
      throw std::invalid_argument("DUSt3R: invalid preprocessed image shape");
    }

    // Both endpoints are host vectors. Let ORT handle transfers for the active provider.
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    constexpr std::array<int64_t, 4> image_shape{1, 3, ONNX_H, ONNX_W};
    constexpr std::array<int64_t, 4> points_shape{1, ONNX_H, ONNX_W, 3};
    constexpr std::array<int64_t, 3> confidence_shape{1, ONNX_H, ONNX_W};
    const auto input = [&](const std::vector<float>& image) {
      return Ort::Value::CreateTensor<float>(memory, const_cast<float*>(image.data()), image.size(),
                                             image_shape.data(), image_shape.size());
    };
    const auto output = [&](std::vector<float>& data, const auto& shape) {
      return Ort::Value::CreateTensor<float>(memory, data.data(), data.size(), shape.data(),
                                             shape.size());
    };

    inference_result result;
    result.pts3d_1.resize(3 * pixels);
    result.conf_1.resize(pixels);
    result.pts3d_2.resize(3 * pixels);
    result.conf_2.resize(pixels);
    const char* input_names[] = {"img1", "img2"};
    const char* output_names[] = {"pts3d_1", "conf_1", "pts3d_2", "conf_2"};
    std::array<Ort::Value, 2> inputs{input(img1_nchw), input(img2_nchw)};
    std::array<Ort::Value, 4> outputs{
        output(result.pts3d_1, points_shape), output(result.conf_1, confidence_shape),
        output(result.pts3d_2, points_shape), output(result.conf_2, confidence_shape)};
    session.Run(Ort::RunOptions{nullptr}, input_names, inputs.data(), inputs.size(), output_names,
                outputs.data(), outputs.size());
    return result;
  }
};

dust3r_inference::dust3r_inference(const std::string& model_path)
    : pimpl_(std::make_unique<impl>(model_path)) {}

dust3r_inference::~dust3r_inference() = default;

inference_result dust3r_inference::inference(const std::vector<float>& img1_nchw,
                                             const std::vector<float>& img2_nchw) {
  return pimpl_->run(img1_nchw, img2_nchw);
}

}  // namespace stargazer::dust3r
