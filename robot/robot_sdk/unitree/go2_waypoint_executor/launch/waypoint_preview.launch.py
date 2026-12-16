"""Headless navigation preview on Go2 factory odometry. All outputs are private."""

import math
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction
from launch.launch_description_sources import FrontendLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace, SetRemap


def include(package, **arguments):
    file = Path(get_package_share_directory(package)) / 'launch' / (package + '.launch')
    return IncludeLaunchDescription(
        FrontendLaunchDescriptionSource(str(file)), launch_arguments=arguments.items()
    )


def preview(context):
    ns = '/' + LaunchConfiguration('robot_namespace').perform(context).strip('/')
    if ns == '/':
        raise ValueError('robot_namespace must identify a robot')
    odom = LaunchConfiguration('odom_topic').perform(context)
    cloud = LaunchConfiguration('cloud_topic').perform(context)
    cruise = float(LaunchConfiguration('cruise_speed_mps').perform(context))
    slowdown = float(LaunchConfiguration('slowdown_distance_m').perform(context))
    if not all(math.isfinite(value) and value > 0 for value in (cruise, slowdown)):
        raise ValueError('cruise_speed_mps and slowdown_distance_m must be positive and finite')
    # The factory cloud is already registered in odom; the factory pose is base_link.
    inputs = {
        '/registered_scan': cloud,
        '/state_estimation': odom,
        '/odom_world': odom,
        '/terrain_cloud': ns + '/terrain_map_ext',
        '/scan_cloud': ns + '/terrain_map',
        '/terrain_local_cloud': cloud,
        '/goal_point': ns + '/planner_goal',
        '/cmd_vel': ns + '/planner_cmd_vel',
    }
    private_topics = """
        tf tf_static api/sport/request way_point far_reach_goal_status
        path free_paths terrain_map terrain_map_ext joy speed stop check_obstacle
        added_obstacles navigation_boundary cloud_clearing map_clearing
        reset_visibility_graph update_visibility_graph planning_attemptable
        runtime planning_time far_traverse_time robot_vgraph decoded_vgraph read_file_dir
        save_file_dir FAR_dynamic_obs_debug FAR_free_debug FAR_new_debug FAR_obs_debug
        FAR_scanGrid_debug FAR_terrain_height_debug local_terrain_map_debug local_terrain_path_debug
        viz_contour_topic viz_graph_topic viz_grid_map_topic viz_node_topic viz_path_topic
        viz_poly_topic viz_viewpoint_extend_topic
    """.split()
    remaps = [SetRemap(src=key, dst=value) for key, value in inputs.items()]
    remaps.extend(SetRemap(src='/' + name, dst=ns + '/' + name) for name in private_topics)
    config_path = Path(get_package_share_directory('far_planner')) / 'config/default.yaml'
    params = yaml.safe_load(config_path.read_text())['far_planner']['ros__parameters']
    return [
        GroupAction(
            [
                PushRosNamespace(ns),
                *remaps,
                # This TF belongs only to this preview. Its map coincides with the factory odom frame.
                Node(
                    package='tf2_ros',
                    executable='static_transform_publisher',
                    name='preview_map',
                    arguments=['0', '0', '0', '0', '0', '0', 'map', 'odom'],
                ),
                include('terrain_analysis'),
                include('terrain_analysis_ext', checkTerrainConn='true'),
                include(
                    'local_planner',
                    autonomyMode='true',
                    is_real_robot='false',
                    sensorOffsetX='0.0',
                    maxSpeed=str(cruise),
                    autonomySpeed=str(cruise),
                    slowDwnDisThre=str(slowdown),
                    stopDisThre='0.10',
                ),
                Node(
                    package='far_planner',
                    executable='far_planner',
                    name='far_planner',
                    parameters=[params],
                    output='screen',
                ),
                Node(
                    package='go2_waypoint_executor',
                    executable='waypoint_sequence',
                    remappings=[('odometry', odom)],
                    output='screen',
                ),
            ]
        )
    ]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument('robot_namespace', default_value='go2_nav_preview'),
            DeclareLaunchArgument('odom_topic', default_value='/utlidar/robot_odom'),
            DeclareLaunchArgument('cloud_topic', default_value='/utlidar/cloud_deskewed'),
            DeclareLaunchArgument(
                'cruise_speed_mps',
                default_value='0.50',
                description='Nominal autonomous planar speed on an open path (m/s)',
            ),
            DeclareLaunchArgument(
                'slowdown_distance_m',
                default_value='0.45',
                description='Slowdown distance from the end of the current local path (m)',
            ),
            OpaqueFunction(function=preview),
        ]
    )
