import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def static_tf(x, y, z, yaw, child):
    return Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        arguments=['--x', x, '--y', y, '--z', z, '--yaw', yaw,
                   '--frame-id', 'base_footprint', '--child-frame-id', child],
    )


def generate_launch_description():
    TURTLEBOT3_MODEL = os.environ['TURTLEBOT3_MODEL']
    model_folder = 'turtlebot3_' + TURTLEBOT3_MODEL
    urdf_path = os.path.join(
        get_package_share_directory('turtlebot3_gazebo'),
        'models', model_folder, 'model.sdf')

    x_pose = LaunchConfiguration('x_pose', default='0.0')
    y_pose = LaunchConfiguration('y_pose', default='0.0')

    declare_x_position_cmd = DeclareLaunchArgument(
        'x_pose', default_value='0.0', description='Robot x position')
    declare_y_position_cmd = DeclareLaunchArgument(
        'y_pose', default_value='0.0', description='Robot y position')

    spawner = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-name', TURTLEBOT3_MODEL, '-file', urdf_path,
                   '-x', x_pose, '-y', y_pose, '-z', '0.01'],
        output='screen',
    )

    bridge_params = os.path.join(
        get_package_share_directory('turtlebot3_gazebo'),
        'params', model_folder + '_bridge.yaml')

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=['--ros-args', '-p', f'config_file:={bridge_params}'],
        output='screen',
    )

    image_bridge = Node(
        package='ros_gz_image',
        executable='image_bridge',
        arguments=['/camera/image_raw', '/d435/image', '/d435/depth_image'],
        output='screen',
    )

    ld = LaunchDescription()
    ld.add_action(declare_x_position_cmd)
    ld.add_action(declare_y_position_cmd)
    ld.add_action(spawner)
    ld.add_action(bridge)

    # Sensor positions on the robot (must match model.sdf)
    ld.add_action(static_tf('0.08', '0', '0.11', '0', 'd435_link'))
    ld.add_action(static_tf('0.08', '0.10', '0.07', '0.35', 'ultrasonic_left_link'))
    ld.add_action(static_tf('0.08', '-0.10', '0.07', '-0.35', 'ultrasonic_right_link'))

    if TURTLEBOT3_MODEL != 'burger':
        ld.add_action(image_bridge)

    return ld
