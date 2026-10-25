import csv
import json
import math
import os
from datetime import datetime

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, Imu, LaserScan, Range
from tf2_ros import Buffer, TransformListener

FRAMES = {'lidar': 'base_scan', 'd435': 'd435_link',
          'ultrasonic_left': 'ultrasonic_left_link', 'ultrasonic_right': 'ultrasonic_right_link'}


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def t_of(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def cone_min(scan):
    v = [r for r in scan.ranges if math.isfinite(r) and scan.range_min <= r <= scan.range_max]
    return min(v) if v else math.inf


class DataLogger(Node):
    def __init__(self):
        super().__init__('data_logger')
        self.declare_parameter('run_name', datetime.now().strftime('run_%Y%m%d_%H%M%S'))
        self.declare_parameter('rate_hz', 10.0)
        self.declare_parameter('image_every', 5)
        self.declare_parameter('ground_truth', True)
        self.run = self.get_parameter('run_name').value
        self.every = int(self.get_parameter('image_every').value)
        self.gt = bool(self.get_parameter('ground_truth').value)
        self.dir = os.path.expanduser(f'~/sensor_data/{self.run}')
        os.makedirs(os.path.join(self.dir, 'frames'), exist_ok=True)

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.m = {}
        store = lambda k: (lambda msg: self.m.__setitem__(k, msg))
        sd = qos_profile_sensor_data
        subs = [
            (LaserScan, 'scan', 'lidar', sd),
            (LaserScan, 'd435/scan', 'd435', 10),
            (Range, 'ultrasonic_left/range', 'usl', 10),
            (Range, 'ultrasonic_left/range_filtered', 'uslf', 10),
            (Range, 'ultrasonic_right/range', 'usr', 10),
            (Range, 'ultrasonic_right/range_filtered', 'usrf', 10),
            (Odometry, 'odom', 'odom', 10),
            (Imu, 'imu', 'imu', sd),
            (TwistStamped, 'cmd_vel', 'cmd', 10),
            (Image, 'd435/depth_image', 'depth', sd),
            (Image, 'd435/image', 'rgb', sd),
            (Odometry, 'ground_truth/odom', 'gt_odom', 10),
            (LaserScan, 'gt/lidar', 'gt_lidar', sd),
            (LaserScan, 'gt/d435_slice', 'gt_d435', sd),
            (LaserScan, 'gt/us_left', 'gt_usl', sd),
            (LaserScan, 'gt/us_right', 'gt_usr', sd),
        ]
        for typ, topic, key, qos in subs:
            self.create_subscription(typ, topic, store(key), qos)

        self.required = ['lidar', 'd435', 'odom']
        if self.gt:
            self.required += ['gt_odom', 'gt_lidar', 'gt_d435', 'gt_usl', 'gt_usr']

        self.f = self.writer = None
        self.row = 0
        self.create_timer(1.0 / self.get_parameter('rate_hz').value, self.tick)
        self.create_timer(5.0, self.status)

    def mounts(self):
        out = {}
        for name, frame in FRAMES.items():
            try:
                tf = self.tf_buffer.lookup_transform('base_footprint', frame, Time())
                t, q = tf.transform.translation, tf.transform.rotation
                out[name] = {'frame': frame, 'x': round(t.x, 4), 'y': round(t.y, 4),
                             'z': round(t.z, 4), 'yaw_deg': round(math.degrees(yaw_of(q)), 2)}
            except Exception:
                out[name] = {'frame': frame, 'error': 'transform not available'}
        return out

    def open_files(self):
        lid, cam = self.m['lidar'], self.m['d435']
        meta = {
            'run': self.run,
            'rate_hz': self.get_parameter('rate_hz').value,
            'ground_truth': self.gt,
            'lidar': {'angle_min': lid.angle_min, 'angle_increment': lid.angle_increment,
                      'count': len(lid.ranges), 'range_min': lid.range_min, 'range_max': lid.range_max},
            'd435_scan': {'angle_min': cam.angle_min, 'angle_increment': cam.angle_increment,
                          'count': len(cam.ranges), 'range_min': cam.range_min, 'range_max': cam.range_max},
            'ultrasonic': {'field_of_view_rad': 0.26, 'range_min': 0.02, 'range_max': 4.0},
            'mounts': self.mounts(),
            'angle_convention': '0 = straight ahead, + = left (counter-clockwise), radians',
            'gt_pose_frame': 'world (Gazebo); odom_* starts at 0,0 at the spawn point',
        }
        with open(os.path.join(self.dir, 'meta.json'), 'w') as jf:
            json.dump(meta, jf, indent=2)

        h = ['t', 'odom_x', 'odom_y', 'odom_yaw', 'odom_v', 'odom_w',
             'imu_wz', 'imu_ax', 'imu_ay', 'cmd_v', 'cmd_w']
        if self.gt:
            h += ['gt_x', 'gt_y', 'gt_yaw']
        h += ['us_left_raw', 'us_left_filt', 'us_right_raw', 'us_right_filt']
        if self.gt:
            h += ['gt_us_left', 'gt_us_right']
        h += [f'lidar_{i:03d}' for i in range(len(lid.ranges))]
        if self.gt:
            h += [f'gt_lidar_{i:03d}' for i in range(len(self.m['gt_lidar'].ranges))]
        h += [f'd435_{i:03d}' for i in range(len(cam.ranges))]
        if self.gt:
            h += [f'gt_d435_{i:03d}' for i in range(len(self.m['gt_d435'].ranges))]
        h += ['frame', 'age_lidar', 'age_d435', 'age_us_left', 'age_us_right']
        self.ncols = len(h)
        self.f = open(os.path.join(self.dir, 'sensors.csv'), 'w', newline='')
        self.writer = csv.writer(self.f)
        self.writer.writerow(h)
        self.get_logger().info(f'Recording to {self.dir} ({self.ncols} columns)')

    def tick(self):
        missing = [k for k in self.required if k not in self.m]
        if missing:
            self.get_logger().info(f'Waiting for: {", ".join(missing)}', throttle_duration_sec=5.0)
            return
        if self.writer is None:
            self.open_files()
        now = self.get_clock().now().nanoseconds * 1e-9
        o, imu, cmd = self.m['odom'], self.m.get('imu'), self.m.get('cmd')
        p, tw = o.pose.pose, o.twist.twist

        row = [f'{now:.3f}', p.position.x, p.position.y, yaw_of(p.orientation),
               tw.linear.x, tw.angular.z]
        row += ([imu.angular_velocity.z, imu.linear_acceleration.x, imu.linear_acceleration.y]
                if imu else ['', '', ''])
        row += [cmd.twist.linear.x, cmd.twist.angular.z] if cmd else [0.0, 0.0]
        if self.gt:
            g = self.m['gt_odom'].pose.pose
            row += [g.position.x, g.position.y, yaw_of(g.orientation)]
        for k in ('usl', 'uslf', 'usr', 'usrf'):
            msg = self.m.get(k)
            row.append(msg.range if msg else '')
        if self.gt:
            row += [cone_min(self.m['gt_usl']), cone_min(self.m['gt_usr'])]
        row += list(self.m['lidar'].ranges)
        if self.gt:
            row += list(self.m['gt_lidar'].ranges)
        row += list(self.m['d435'].ranges)
        if self.gt:
            row += list(self.m['gt_d435'].ranges)
        row.append(self.save_frames() if self.every > 0 and self.row % self.every == 0 else '')
        for k in ('lidar', 'd435', 'usl', 'usr'):
            msg = self.m.get(k)
            row.append(f'{now - t_of(msg.header.stamp):.3f}' if msg else '')

        if len(row) != self.ncols:
            self.get_logger().warn('Row length changed; skipping row', throttle_duration_sec=5.0)
            return
        self.writer.writerow(row)
        self.row += 1
        if self.row % 10 == 0:
            self.f.flush()

    def save_frames(self):
        name = f'{self.row:06d}'
        d, rgb = self.m.get('depth'), self.m.get('rgb')
        base = os.path.join(self.dir, 'frames', name)
        if d is not None and d.encoding == '32FC1':
            np.save(base + '_depth.npy', np.frombuffer(d.data, np.float32).reshape(d.height, d.width))
        if rgb is not None and rgb.encoding in ('rgb8', 'bgr8'):
            np.save(base + '_rgb.npy', np.frombuffer(rgb.data, np.uint8).reshape(rgb.height, rgb.width, 3))
        return name

    def status(self):
        if self.writer is not None:
            missing = [k for k in ('usl', 'usr', 'uslf', 'usrf', 'imu') if k not in self.m]
            note = f' (not receiving: {", ".join(missing)})' if missing else ''
            self.get_logger().info(f'{self.row} rows saved{note}')

    def close(self):
        if self.f:
            self.f.close()
            self.get_logger().info(f'Saved {self.row} rows to {self.dir}')


def main():
    rclpy.init()
    node = DataLogger()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()


if __name__ == '__main__':
    main()
