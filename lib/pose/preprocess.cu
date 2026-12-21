#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cudnn.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "device_launch_parameters.h"
#include "preprocess.hpp"

namespace stargazer {
enum {
  INTER_BITS = 5,
  INTER_TAB_SIZE = (1 << INTER_BITS),
};

#define CUDA_SAFE_CALL(func)                                                                       \
  do {                                                                                             \
    cudaError_t err = (func);                                                                      \
    if (err != cudaSuccess) {                                                                      \
      fprintf(stderr, "[Error] %s (error code: %d) at %s line %d\n", cudaGetErrorString(err), err, \
              __FILE__, __LINE__);                                                                 \
      exit(err);                                                                                   \
    }                                                                                              \
  } while (0)

template <typename _Tp>
__host__ __device__ inline _Tp saturate_cast(float v);

template <typename _Tp>
__host__ __device__ inline _Tp saturate_cast(int v);

template <>
inline int saturate_cast<int>(float v) {
  return lrintf(v);
}

template <>
inline short saturate_cast<short>(int v) {
  return (short)((unsigned)(v - SHRT_MIN) <= (unsigned)USHRT_MAX ? v : v > 0 ? SHRT_MAX : SHRT_MIN);
}

template <>
inline uchar saturate_cast<uchar>(int v) {
  return (uchar)((unsigned)v <= UCHAR_MAX ? v : v > 0 ? UCHAR_MAX : 0);
}
template <>
inline short saturate_cast<short>(float v) {
  int iv = lrintf(v);
  return saturate_cast<short>(iv);
}

__global__ void preprocess_kernel(const uint8_t* src_data, int src_width, int src_height,
                                  int src_step, float* dst_data, int dst_width, int dst_height,
                                  int dst_step, float3 m0, float3 m1, float3 mean, float3 std) {
  const int x = blockDim.x * blockIdx.x + threadIdx.x;
  const int y = blockDim.y * blockIdx.y + threadIdx.y;

  if (x >= dst_width || y >= dst_height) {
    return;
  }

  constexpr int INTER_REMAP_COEF_BITS = 15;
  constexpr int INTER_REMAP_COEF_SCALE = 1 << INTER_REMAP_COEF_BITS;

  const int AB_BITS = max(10, (int)INTER_BITS);
  const int AB_SCALE = 1 << AB_BITS;
  const int round_delta = AB_SCALE / INTER_TAB_SIZE / 2;

  const int adelta = saturate_cast<int>(m0.x * x * AB_SCALE);
  const int bdelta = saturate_cast<int>(m1.x * x * AB_SCALE);

  const int temp_u = saturate_cast<int>((m0.y * y + m0.z) * AB_SCALE) + round_delta;
  const int temp_v = saturate_cast<int>((m1.y * y + m1.z) * AB_SCALE) + round_delta;

  const int u = (temp_u + adelta) >> (AB_BITS - INTER_BITS);
  const int v = (temp_v + bdelta) >> (AB_BITS - INTER_BITS);

  const int iu = saturate_cast<int16_t>(u >> INTER_BITS);
  const int iv = saturate_cast<int16_t>(v >> INTER_BITS);

  const int au = (u & (INTER_TAB_SIZE - 1));
  const int av = (v & (INTER_TAB_SIZE - 1));

  short4 sv_r = make_short4(0, 0, 0, 0);
  short4 sv_g = make_short4(0, 0, 0, 0);
  short4 sv_b = make_short4(0, 0, 0, 0);

  if (iu < src_width && iv < src_height && iu >= 0 && iv >= 0) {
    sv_b.x = src_data[iv * src_step + iu * 3 + 0];
    sv_g.x = src_data[iv * src_step + iu * 3 + 1];
    sv_r.x = src_data[iv * src_step + iu * 3 + 2];
  }
  if ((iu + 1) < src_width && iv < src_height && (iu + 1) >= 0 && iv >= 0) {
    sv_b.y = src_data[iv * src_step + (iu + 1) * 3 + 0];
    sv_g.y = src_data[iv * src_step + (iu + 1) * 3 + 1];
    sv_r.y = src_data[iv * src_step + (iu + 1) * 3 + 2];
  }
  if (iu < src_width && (iv + 1) < src_height && iu >= 0 && (iv + 1) >= 0) {
    sv_b.z = src_data[(iv + 1) * src_step + iu * 3 + 0];
    sv_g.z = src_data[(iv + 1) * src_step + iu * 3 + 1];
    sv_r.z = src_data[(iv + 1) * src_step + iu * 3 + 2];
  }
  if ((iu + 1) < src_width && (iv + 1) < src_height && (iu + 1) >= 0 && (iv + 1) >= 0) {
    sv_b.w = src_data[(iv + 1) * src_step + (iu + 1) * 3 + 0];
    sv_g.w = src_data[(iv + 1) * src_step + (iu + 1) * 3 + 1];
    sv_r.w = src_data[(iv + 1) * src_step + (iu + 1) * 3 + 2];
  }

  const float table_scale = 1.f / INTER_TAB_SIZE;

  short4 w;
  w.x = saturate_cast<int16_t>((1.0f - au * table_scale) * (1.0f - av * table_scale) *
                               INTER_REMAP_COEF_SCALE);
  w.y = saturate_cast<int16_t>((au * table_scale) * (1.0f - av * table_scale) *
                               INTER_REMAP_COEF_SCALE);
  w.z = saturate_cast<int16_t>((1.0f - au * table_scale) * (av * table_scale) *
                               INTER_REMAP_COEF_SCALE);
  w.w = saturate_cast<int16_t>((au * table_scale) * (av * table_scale) * INTER_REMAP_COEF_SCALE);

  constexpr auto bits = INTER_REMAP_COEF_BITS;
  constexpr auto shift = bits;
  constexpr auto delta = 1 << (bits - 1);

  const int dst_r = saturate_cast<uint8_t>(
      (sv_r.x * w.x + sv_r.y * w.y + sv_r.z * w.z + sv_r.w * w.w + delta) >> shift);
  const int dst_g = saturate_cast<uint8_t>(
      (sv_g.x * w.x + sv_g.y * w.y + sv_g.z * w.z + sv_g.w * w.w + delta) >> shift);
  const int dst_b = saturate_cast<uint8_t>(
      (sv_b.x * w.x + sv_b.y * w.y + sv_b.z * w.z + sv_b.w * w.w + delta) >> shift);

  float* dst_data_r = dst_data;
  float* dst_data_g = dst_data + dst_step * dst_height;
  float* dst_data_b = dst_data + dst_step * dst_height * 2;

  dst_data_r[y * dst_step + x] = (dst_r / 255.0f - mean.x) / std.x;
  dst_data_g[y * dst_step + x] = (dst_g / 255.0f - mean.y) / std.y;
  dst_data_b[y * dst_step + x] = (dst_b / 255.0f - mean.z) / std.z;
}

__device__ inline void sample_bilinear_bgr_zero(const uint8_t* src, int src_w, int src_h,
                                                int src_step, float u, float v, float& out_b,
                                                float& out_g, float& out_r) {
  const int x0 = static_cast<int>(floorf(u));
  const int y0 = static_cast<int>(floorf(v));
  const int x1 = x0 + 1;
  const int y1 = y0 + 1;
  const float wx = u - static_cast<float>(x0);
  const float wy = v - static_cast<float>(y0);

  const float w00 = (1.0f - wx) * (1.0f - wy);
  const float w10 = wx * (1.0f - wy);
  const float w01 = (1.0f - wx) * wy;
  const float w11 = wx * wy;

  float b = 0.0f;
  float g = 0.0f;
  float r = 0.0f;

  if (x0 >= 0 && x0 < src_w && y0 >= 0 && y0 < src_h) {
    const uint8_t* p = src + y0 * src_step + x0 * 3;
    b += w00 * static_cast<float>(p[0]);
    g += w00 * static_cast<float>(p[1]);
    r += w00 * static_cast<float>(p[2]);
  }
  if (x1 >= 0 && x1 < src_w && y0 >= 0 && y0 < src_h) {
    const uint8_t* p = src + y0 * src_step + x1 * 3;
    b += w10 * static_cast<float>(p[0]);
    g += w10 * static_cast<float>(p[1]);
    r += w10 * static_cast<float>(p[2]);
  }
  if (x0 >= 0 && x0 < src_w && y1 >= 0 && y1 < src_h) {
    const uint8_t* p = src + y1 * src_step + x0 * 3;
    b += w01 * static_cast<float>(p[0]);
    g += w01 * static_cast<float>(p[1]);
    r += w01 * static_cast<float>(p[2]);
  }
  if (x1 >= 0 && x1 < src_w && y1 >= 0 && y1 < src_h) {
    const uint8_t* p = src + y1 * src_step + x1 * 3;
    b += w11 * static_cast<float>(p[0]);
    g += w11 * static_cast<float>(p[1]);
    r += w11 * static_cast<float>(p[2]);
  }

  out_b = b;
  out_g = g;
  out_r = r;
}

__device__ inline void sample_bilinear_bgr_clamp(const uint8_t* src, int src_w, int src_h,
                                                 int src_step, float u, float v, float& out_b,
                                                 float& out_g, float& out_r) {
  const int x0 = max(0, min(src_w - 1, static_cast<int>(floorf(u))));
  const int y0 = max(0, min(src_h - 1, static_cast<int>(floorf(v))));
  const int x1 = max(0, min(src_w - 1, x0 + 1));
  const int y1 = max(0, min(src_h - 1, y0 + 1));
  const float wx = fminf(fmaxf(u - floorf(u), 0.0f), 1.0f);
  const float wy = fminf(fmaxf(v - floorf(v), 0.0f), 1.0f);

  const float w00 = (1.0f - wx) * (1.0f - wy);
  const float w10 = wx * (1.0f - wy);
  const float w01 = (1.0f - wx) * wy;
  const float w11 = wx * wy;

  const uint8_t* p00 = src + y0 * src_step + x0 * 3;
  const uint8_t* p10 = src + y0 * src_step + x1 * 3;
  const uint8_t* p01 = src + y1 * src_step + x0 * 3;
  const uint8_t* p11 = src + y1 * src_step + x1 * 3;

  out_b = w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0];
  out_g = w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1];
  out_r = w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2];
}

__global__ void preprocess_letterbox_kernel(const uint8_t* src_bgr, int src_width, int src_height,
                                            int src_step, float* dst_rgb_chw, int dst_width,
                                            int dst_height, int pad_x, int pad_y, int resized_width,
                                            int resized_height, float pad_value, float3 mean_rgb,
                                            float3 std_rgb) {
  const int x = blockDim.x * blockIdx.x + threadIdx.x;
  const int y = blockDim.y * blockIdx.y + threadIdx.y;
  if (x >= dst_width || y >= dst_height) {
    return;
  }

  float b = pad_value;
  float g = pad_value;
  float r = pad_value;

  const int rx = x - pad_x;
  const int ry = y - pad_y;
  if (rx >= 0 && rx < resized_width && ry >= 0 && ry < resized_height) {
    const float u =
        (static_cast<float>(rx) + 0.5f) * static_cast<float>(src_width) / resized_width - 0.5f;
    const float v =
        (static_cast<float>(ry) + 0.5f) * static_cast<float>(src_height) / resized_height - 0.5f;
    sample_bilinear_bgr_clamp(src_bgr, src_width, src_height, src_step, u, v, b, g, r);
  }

  const int plane_size = dst_width * dst_height;
  const int idx = y * dst_width + x;
  dst_rgb_chw[idx] = (r - mean_rgb.x) / std_rgb.x;
  dst_rgb_chw[plane_size + idx] = (g - mean_rgb.y) / std_rgb.y;
  dst_rgb_chw[2 * plane_size + idx] = (b - mean_rgb.z) / std_rgb.z;
}

__global__ void preprocess_undistort_crop_kernel(const uint8_t* src_bgr, int src_width,
                                                 int src_height, int src_step, float* dst_rgb_chw,
                                                 int dst_width, int dst_height, float roi_cx,
                                                 float roi_cy, float roi_scale, float fx, float fy,
                                                 float cx, float cy, float k1, float k2, float p1,
                                                 float p2, float k3, int flip_x, float3 mean_rgb,
                                                 float3 std_rgb) {
  const int x = blockDim.x * blockIdx.x + threadIdx.x;
  const int y = blockDim.y * blockIdx.y + threadIdx.y;
  if (x >= dst_width || y >= dst_height) {
    return;
  }

  const float x_eff = flip_x ? static_cast<float>(dst_width - 1 - x) : static_cast<float>(x);
  const float u_undist = roi_cx + (x_eff - 0.5f * static_cast<float>(dst_width)) * roi_scale;
  const float v_undist =
      roi_cy + (static_cast<float>(y) - 0.5f * static_cast<float>(dst_height)) * roi_scale;

  float u_src = u_undist;
  float v_src = v_undist;
  const bool has_distortion = (k1 != 0.0f || k2 != 0.0f || p1 != 0.0f || p2 != 0.0f || k3 != 0.0f);
  if (has_distortion && fx > 0.0f && fy > 0.0f) {
    const float xn = (u_undist - cx) / fx;
    const float yn = (v_undist - cy) / fy;
    const float r2 = xn * xn + yn * yn;
    const float r4 = r2 * r2;
    const float r6 = r4 * r2;
    const float radial = 1.0f + k1 * r2 + k2 * r4 + k3 * r6;
    const float x_d = xn * radial + 2.0f * p1 * xn * yn + p2 * (r2 + 2.0f * xn * xn);
    const float y_d = yn * radial + p1 * (r2 + 2.0f * yn * yn) + 2.0f * p2 * xn * yn;
    u_src = fx * x_d + cx;
    v_src = fy * y_d + cy;
  }

  float b = 0.0f;
  float g = 0.0f;
  float r = 0.0f;
  sample_bilinear_bgr_zero(src_bgr, src_width, src_height, src_step, u_src, v_src, b, g, r);

  const int plane_size = dst_width * dst_height;
  const int idx = y * dst_width + x;
  dst_rgb_chw[idx] = (r - mean_rgb.x) / std_rgb.x;
  dst_rgb_chw[plane_size + idx] = (g - mean_rgb.y) / std_rgb.y;
  dst_rgb_chw[2 * plane_size + idx] = (b - mean_rgb.z) / std_rgb.z;
}

__global__ void decode_simcc_kernel(const float* simcc_x, const float* simcc_y, float* dst_xy_score,
                                    int total_joints, int simcc_x_len, int simcc_y_len,
                                    int flip_x) {
  const int idx = blockIdx.x;
  if (idx >= total_joints) {
    return;
  }

  constexpr int kThreads = 256;
  __shared__ float s_val[kThreads];
  __shared__ int s_idx[kThreads];

  const int tid = threadIdx.x;

  const float* sx = simcc_x + idx * simcc_x_len;
  float best_v = -1e30f;
  int best_i = 0;
  for (int k = tid; k < simcc_x_len; k += kThreads) {
    const float v = sx[k];
    if (v > best_v) {
      best_v = v;
      best_i = k;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();

  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (s_val[tid + stride] > s_val[tid] ||
          (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
        s_val[tid] = s_val[tid + stride];
        s_idx[tid] = s_idx[tid + stride];
      }
    }
    __syncthreads();
  }

  const float px = s_val[0];
  const int ix = s_idx[0];
  __syncthreads();

  const float* sy = simcc_y + idx * simcc_y_len;
  best_v = -1e30f;
  best_i = 0;
  for (int k = tid; k < simcc_y_len; k += kThreads) {
    const float v = sy[k];
    if (v > best_v) {
      best_v = v;
      best_i = k;
    }
  }
  s_val[tid] = best_v;
  s_idx[tid] = best_i;
  __syncthreads();

  for (int stride = kThreads / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      if (s_val[tid + stride] > s_val[tid] ||
          (s_val[tid + stride] == s_val[tid] && s_idx[tid + stride] < s_idx[tid])) {
        s_val[tid] = s_val[tid + stride];
        s_idx[tid] = s_idx[tid + stride];
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    const float py = s_val[0];
    const int iy = s_idx[0];
    float x_crop = static_cast<float>(ix) * 0.5f;
    if (flip_x) {
      x_crop = static_cast<float>(simcc_x_len / 2 - 1) - x_crop;
    }
    dst_xy_score[idx * 3 + 0] = x_crop;
    dst_xy_score[idx * 3 + 1] = static_cast<float>(iy) * 0.5f;
    dst_xy_score[idx * 3 + 2] = 0.5f * (px + py);
  }
}

void preprocess_cuda(const uint8_t* src_data, int src_width, int src_height, int src_step,
                     float* dst_data, int dst_width, int dst_height, int dst_step, cv::Mat trans,
                     const std::array<float, 3>& mean, const std::array<float, 3>& std) {
  double M[6] = {0};
  cv::Mat matM(2, 3, CV_64F, M);
  trans.convertTo(matM, matM.type());
  {
    double D = M[0] * M[4] - M[1] * M[3];
    D = D != 0 ? 1. / D : 0;
    double A11 = M[4] * D, A22 = M[0] * D;
    M[0] = A11;
    M[1] *= -D;
    M[3] *= -D;
    M[4] = A22;
    double b1 = -M[0] * M[2] - M[1] * M[5];
    double b2 = -M[3] * M[2] - M[4] * M[5];
    M[2] = b1;
    M[5] = b2;
  }

  {
    dim3 block(64, 1024 / 64, 1);
    dim3 grid((dst_width + block.x - 1) / block.x, (dst_height + block.y - 1) / block.y, 1);

    preprocess_kernel<<<grid, block, 0, 0>>>(
        src_data, src_width, src_height, src_step, dst_data, dst_width, dst_height, dst_step,
        make_float3(M[0], M[1], M[2]), make_float3(M[3], M[4], M[5]),
        make_float3(mean[0], mean[1], mean[2]), make_float3(std[0], std[1], std[2]));
  }
}

void preprocess_cuda(const uint8_t* src_data, int src_width, int src_height, int src_step,
                     float* dst_data, int dst_width, int dst_height, int dst_step,
                     const std::array<float, 3>& mean, const std::array<float, 3>& std) {
  const auto&& image_size = cv::Size2f(src_width, src_height);
  const auto&& resized_size = cv::Size2f(dst_width, dst_height);

  const auto get_scale = [](const cv::Size2f& image_size, const cv::Size2f& resized_size) {
    float w_pad, h_pad;
    if (image_size.width / resized_size.width < image_size.height / resized_size.height) {
      w_pad = image_size.height / resized_size.height * resized_size.width;
      h_pad = image_size.height;
    } else {
      w_pad = image_size.width;
      h_pad = image_size.width / resized_size.width * resized_size.height;
    }

    return cv::Size2f(w_pad / 200.0, h_pad / 200.0);
  };

  const auto scale = get_scale(image_size, resized_size);
  const auto center = cv::Point2f(image_size.width / 2.0f, image_size.height / 2.0f);

  const auto trans = get_transform(center, scale, resized_size);

  preprocess_cuda(src_data, src_width, src_height, src_step, dst_data, dst_width, dst_height,
                  dst_step, trans, mean, std);
}

void preprocess_letterbox_gpu(const uint8_t* src_bgr, int src_width, int src_height, int src_step,
                              float* dst_rgb_chw, int dst_width, int dst_height,
                              const letterbox_params_t& params, uint8_t pad_value,
                              const std::array<float, 3>& mean_rgb,
                              const std::array<float, 3>& std_rgb, void* stream) {
  dim3 block(32, 16, 1);
  dim3 grid((dst_width + block.x - 1) / block.x, (dst_height + block.y - 1) / block.y, 1);
  cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
  preprocess_letterbox_kernel<<<grid, block, 0, cuda_stream>>>(
      src_bgr, src_width, src_height, src_step, dst_rgb_chw, dst_width, dst_height, params.pad_x,
      params.pad_y, params.resized_width, params.resized_height, static_cast<float>(pad_value),
      make_float3(mean_rgb[0], mean_rgb[1], mean_rgb[2]),
      make_float3(std_rgb[0], std_rgb[1], std_rgb[2]));
}

void preprocess_undistort_crop_gpu(const uint8_t* src_bgr, int src_width, int src_height,
                                   int src_step, float* dst_rgb_chw, int dst_width, int dst_height,
                                   float roi_cx, float roi_cy, float roi_scale, float fx, float fy,
                                   float cx, float cy, const std::array<float, 5>& dist_coeffs,
                                   bool flip_x, const std::array<float, 3>& mean_rgb,
                                   const std::array<float, 3>& std_rgb, void* stream) {
  dim3 block(32, 16, 1);
  dim3 grid((dst_width + block.x - 1) / block.x, (dst_height + block.y - 1) / block.y, 1);
  cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
  preprocess_undistort_crop_kernel<<<grid, block, 0, cuda_stream>>>(
      src_bgr, src_width, src_height, src_step, dst_rgb_chw, dst_width, dst_height, roi_cx, roi_cy,
      roi_scale, fx, fy, cx, cy, dist_coeffs[0], dist_coeffs[1], dist_coeffs[2], dist_coeffs[3],
      dist_coeffs[4], flip_x ? 1 : 0, make_float3(mean_rgb[0], mean_rgb[1], mean_rgb[2]),
      make_float3(std_rgb[0], std_rgb[1], std_rgb[2]));
}

void decode_simcc_gpu(const float* simcc_x, const float* simcc_y, float* dst_xy_score, int batch,
                      int num_joints, int simcc_x_len, int simcc_y_len, bool flip_x, void* stream) {
  const int total_joints = batch * num_joints;
  if (total_joints <= 0) {
    return;
  }
  cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
  decode_simcc_kernel<<<total_joints, 256, 0, cuda_stream>>>(
      simcc_x, simcc_y, dst_xy_score, total_joints, simcc_x_len, simcc_y_len, flip_x ? 1 : 0);
}
}  // namespace stargazer
