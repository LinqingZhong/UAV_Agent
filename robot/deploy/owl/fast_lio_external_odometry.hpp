#pragma once

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace owl_odometry
{
using Covariance = Eigen::Matrix<double, 6, 6>;
using StateCovariance = Eigen::Matrix<double, 23, 23>;

struct Estimate
{
    Eigen::Vector3d body_velocity;
    Covariance pose_covariance;
    Covariance twist_covariance;
};

// FAST-LIO error state: position, attitude, lidar rotation/translation, velocity,
// gyro bias, accelerometer bias, gravity. ROS twist is expressed in child_frame_id.
inline Estimate convert(const Eigen::Matrix3d &rotation, const Eigen::Vector3d &world_velocity,
                        const StateCovariance &covariance, double gyro_variance)
{
    Estimate result;
    result.body_velocity = rotation.transpose() * world_velocity;
    Covariance pose_jacobian = Covariance::Identity();
    pose_jacobian.block<3, 3>(3, 3) = rotation;
    result.pose_covariance = pose_jacobian * covariance.block<6, 6>(0, 0) * pose_jacobian.transpose();

    Eigen::Matrix<double, 6, 23> twist_jacobian = Eigen::Matrix<double, 6, 23>::Zero();
    const auto &v = result.body_velocity;
    Eigen::Matrix3d skew;
    skew << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
    twist_jacobian.block<3, 3>(0, 3) = skew;
    twist_jacobian.block<3, 3>(0, 12) = rotation.transpose();
    twist_jacobian.block<3, 3>(3, 15) = -Eigen::Matrix3d::Identity();
    result.twist_covariance = twist_jacobian * covariance * twist_jacobian.transpose();
    result.twist_covariance.block<3, 3>(3, 3).diagonal().array() += gyro_variance;
    return result;
}
} // namespace owl_odometry
