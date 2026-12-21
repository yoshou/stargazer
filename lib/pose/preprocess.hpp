#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace stargazer {
inline cv::Mat get_transform(const cv::Point2f& center, const cv::Size2f& scale,
                             const cv::Size2f& output_size) {
  const auto get_tri_3rd_point = [](const cv::Point2f& a, const cv::Point2f& b) {
    const auto direct = a - b;
    return b + cv::Point2f(-direct.y, direct.x);
  };

  const auto get_affine_transform = [&](const cv::Point2f& center, const cv::Size2f& scale,
                                        const cv::Size2f& output_size) {
    const auto src_w = scale.width * 200.0;
    const auto src_h = scale.height * 200.0;
    const auto dst_w = output_size.width;
    const auto dst_h = output_size.height;

    cv::Point2f src_dir, dst_dir;
    if (src_w >= src_h) {
      src_dir = cv::Point2f(0, src_w * -0.5);
      dst_dir = cv::Point2f(0, dst_w * -0.5);
    } else {
      src_dir = cv::Point2f(src_h * -0.5, 0);
      dst_dir = cv::Point2f(dst_h * -0.5, 0);
    }

    const auto src_tri_a = center;
    const auto src_tri_b = center + src_dir;
    const auto src_tri_c = get_tri_3rd_point(src_tri_a, src_tri_b);
    cv::Point2f src_tri[3] = {src_tri_a, src_tri_b, src_tri_c};

    const auto dst_tri_a = cv::Point2f(dst_w * 0.5, dst_h * 0.5);
    const auto dst_tri_b = dst_tri_a + dst_dir;
    const auto dst_tri_c = get_tri_3rd_point(dst_tri_a, dst_tri_b);

    cv::Point2f dst_tri[3] = {dst_tri_a, dst_tri_b, dst_tri_c};

    return cv::getAffineTransform(src_tri, dst_tri);
  };

  return get_affine_transform(center, scale, output_size);
}

void preprocess_cuda(const uint8_t* src_data, int src_width, int src_height, int src_step,
                     float* dst_data, int dst_width, int dst_height, int dst_step, cv::Mat trans,
                     const std::array<float, 3>& mean, const std::array<float, 3>& std);
void preprocess_cuda(const uint8_t* src_data, int src_width, int src_height, int src_step,
                     float* dst_data, int dst_width, int dst_height, int dst_step,
                     const std::array<float, 3>& mean, const std::array<float, 3>& std);

// Letterbox geometry metadata mapping destination pixels back to source pixels:
// src_x = (dst_x - pad_x) / scale, src_y = (dst_y - pad_y) / scale.
struct letterbox_params_t {
  float scale = 1.0f;
  int resized_width = 0;
  int resized_height = 0;
  int pad_x = 0;
  int pad_y = 0;
};

inline letterbox_params_t compute_letterbox_params(int src_width, int src_height, int dst_width,
                                                   int dst_height) {
  letterbox_params_t p;
  if (src_width <= 0 || src_height <= 0 || dst_width <= 0 || dst_height <= 0) {
    return p;
  }
  const float sx = static_cast<float>(dst_width) / static_cast<float>(src_width);
  const float sy = static_cast<float>(dst_height) / static_cast<float>(src_height);
  p.scale = std::min(sx, sy);
  p.resized_width = std::max(1, static_cast<int>(std::lround(src_width * p.scale)));
  p.resized_height = std::max(1, static_cast<int>(std::lround(src_height * p.scale)));
  p.pad_x = (dst_width - p.resized_width) / 2;
  p.pad_y = (dst_height - p.resized_height) / 2;
  return p;
}

// Aspect-preserving constant-padded letterbox resize + BGR-to-RGB ImageNet normalization.
// Output layout is planar CHW (R, G, B) in float32. mean_rgb and std_rgb are in [0, 255] scale.
// stream is a hipStream_t (ROCm) or cudaStream_t (CUDA) passed as void* (nullptr = default stream).
void preprocess_letterbox_gpu(const uint8_t* src_bgr, int src_width, int src_height, int src_step,
                              float* dst_rgb_chw, int dst_width, int dst_height,
                              const letterbox_params_t& params, uint8_t pad_value,
                              const std::array<float, 3>& mean_rgb,
                              const std::array<float, 3>& std_rgb, void* stream = nullptr);

// Fused Brown-Conrady undistorted affine crop + optional horizontal flip + BGR-to-RGB
// normalization. Samples raw distorted BGR src_bgr so that the output crop corresponds to an
// undistorted image with pinhole intrinsics (fx, fy, cx, cy) warped by:
//   u_undist = roi_cx + (x_eff - dst_width * 0.5) * roi_scale
//   v_undist = roi_cy + (y - dst_height * 0.5) * roi_scale
// where x_eff = flip_x ? (dst_width - 1 - x) : x.
// Output layout is planar CHW (R, G, B) in float32. mean_rgb and std_rgb are in [0, 255] scale.
void preprocess_undistort_crop_gpu(const uint8_t* src_bgr, int src_width, int src_height,
                                   int src_step, float* dst_rgb_chw, int dst_width, int dst_height,
                                   float roi_cx, float roi_cy, float roi_scale, float fx, float fy,
                                   float cx, float cy, const std::array<float, 5>& dist_coeffs,
                                   bool flip_x, const std::array<float, 3>& mean_rgb,
                                   const std::array<float, 3>& std_rgb, void* stream = nullptr);

// Decode SimCC X/Y 1D distributions directly on GPU into packed [batch, num_joints, 3]
// (x_crop, y_crop, score). When flip_x is true, mirrors x_crop = (simcc_x_len / 2 - 1) - x_crop.
void decode_simcc_gpu(const float* simcc_x, const float* simcc_y, float* dst_xy_score, int batch,
                      int num_joints, int simcc_x_len, int simcc_y_len, bool flip_x,
                      void* stream = nullptr);
}  // namespace stargazer
