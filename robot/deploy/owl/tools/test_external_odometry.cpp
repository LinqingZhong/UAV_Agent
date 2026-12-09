#include "../fast_lio_external_odometry.hpp"
#include <cassert>
#include <cmath>
#include <iostream>

int main()
{
    using namespace owl_odometry;
    StateCovariance covariance = StateCovariance::Zero();
    covariance.diagonal().segment<3>(0) << 0.01, 0.02, 0.03;
    covariance.diagonal().segment<3>(3) << 0.001, 0.002, 0.003;
    covariance.diagonal().segment<3>(12) << 0.04, 0.05, 0.06;
    covariance.diagonal().segment<3>(15).setConstant(0.004);
    const Eigen::Matrix3d rotation = Eigen::AngleAxisd(std::acos(-1.0) / 2,
                                                     Eigen::Vector3d::UnitZ()).toRotationMatrix();
    const auto stationary = convert(rotation, Eigen::Vector3d::Zero(), covariance, 0.1);
    assert(stationary.body_velocity.isZero());
    assert(std::abs(stationary.pose_covariance(0, 0) - 0.01) < 1e-12);
    assert(std::abs(stationary.pose_covariance(3, 3) - 0.002) < 1e-12);
    assert(std::abs(stationary.twist_covariance(0, 0) - 0.05) < 1e-12);
    assert(std::abs(stationary.twist_covariance(2, 2) - 0.06) < 1e-12);
    assert(std::abs(stationary.twist_covariance(3, 3) - 0.104) < 1e-12);

    const Eigen::Vector3d world_velocity(1.0, 0.0, 0.25);
    const auto moving = convert(rotation, world_velocity, covariance, 0.1);
    assert((moving.body_velocity - Eigen::Vector3d(0.0, -1.0, 0.25)).norm() < 1e-12);
    assert((rotation * moving.body_velocity - world_velocity).norm() < 1e-12);
    assert(moving.twist_covariance.isApprox(moving.twist_covariance.transpose()));

    // Check the attitude contribution against a finite-difference perturbation.
    const Eigen::Vector3d delta(1e-6, -2e-6, 3e-6);
    const Eigen::Matrix3d perturbed = rotation *
        Eigen::AngleAxisd(delta.norm(), delta.normalized()).toRotationMatrix();
    const Eigen::Vector3d expected = moving.body_velocity + moving.body_velocity.cross(delta);
    assert((perturbed.transpose() * world_velocity - expected).norm() < 1e-10);
    std::cout << "External odometry frame/covariance checks passed\n";
}
