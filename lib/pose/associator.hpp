#pragma once

#include <Eigen/Core>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace stargazer::mvpose {

// MVPose/CamStyle pairwise_affinity. One person per column. Empty means no appearance evidence.
Eigen::MatrixXf pairwise_affinity(const Eigen::MatrixXf& features);

// All crops belong to a single synchronized frame. Only the model persists across calls.
class associator {
 public:
  explicit associator(const std::string& model_dir, int device = 0);
  ~associator();

  Eigen::MatrixXf affinity(const std::vector<cv::Mat>& bgr_crops);

 private:
  struct encoder;
  std::unique_ptr<encoder> model_;
};

}  // namespace stargazer::mvpose
