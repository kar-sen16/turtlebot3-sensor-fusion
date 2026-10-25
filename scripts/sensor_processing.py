import math
from collections import deque

import numpy as np
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, LaserScan, Range


# ============ 1) ULTRASONIC: median filter -> Kalman filter ============
class Kalman1D:
    def __init__(self, q, r):
        self.q, self.r = q, r
        self.reset()

    def reset(self):
        self.x, self.p = None, 1.0

    def update(self, z):
        if self.x is None:
            self.x, self.p = z, self.r
            return self.x
        self.p += self.q
        k = self.p / (self.p + self.r)
        self.x += k * (z - self.x)
        self.p *= (1 - k)
        return self.x


class UltrasonicFilter(Node):
    def __init__(self):
        super().__init__('ultrasonic_filter')
        self.declare_parameter('median_window', 5)
        self.declare_parameter('kalman_q', 0.0005)
        self.declare_parameter('kalman_r', 0.0004)
        self.declare_parameter('max_misses', 3)
        n = self.get_parameter('median_window').value
        q = self.get_parameter('kalman_q').value
        r = self.get_parameter('kalman_r').value
        self.max_misses = self.get_parameter('max_misses').value
        self.s = {}
        for name in ['ultrasonic_left', 'ultrasonic_right']:
            self.s[name] = {
                'win': deque(maxlen=n), 'kf': Kalman1D(q, r), 'miss': 0,
                'pub': self.create_publisher(Range, f'{name}/range_filtered', 10)}
            self.create_subscription(Range, f'{name}/range',
                                     lambda m, nm=name: self.on_range(m, nm), 10)

    def on_range(self, msg, name):
        s = self.s[name]
        out = Range()
        out.header = msg.header
        out.radiation_type = msg.radiation_type
        out.field_of_view = msg.field_of_view
        out.min_range, out.max_range = msg.min_range, msg.max_range
        if math.isfinite(msg.range):
            s['miss'] = 0
            s['win'].append(msg.range)
            out.range = s['kf'].update(float(np.median(s['win'])))
        else:
            s['miss'] += 1
            if s['miss'] >= self.max_misses or s['kf'].x is None:
                s['win'].clear()
                s['kf'].reset()
                out.range = math.inf
            else:
                out.range = s['kf'].x
        s['pub'].publish(out)


# ============ 2) LIDAR: keep only a field of view ============
class LidarFov(Node):
    def __init__(self):
        super().__init__('lidar_fov')
        self.declare_parameter('fov_deg', 87.0)
        self.declare_parameter('centre_deg', 0.0)
        self.pub = self.create_publisher(LaserScan, 'scan_fov', 10)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)

    def on_scan(self, msg):
        half = math.radians(self.get_parameter('fov_deg').value) / 2
        centre = math.radians(self.get_parameter('centre_deg').value)
        rays = []
        for i, r in enumerate(msg.ranges):
            a = msg.angle_min + i * msg.angle_increment - centre
            a = math.atan2(math.sin(a), math.cos(a))
            if abs(a) <= half + 1e-6:
                rays.append((a, r))
        if not rays:
            return
        rays.sort()
        out = LaserScan()
        out.header = msg.header
        out.angle_min = rays[0][0] + centre
        out.angle_increment = msg.angle_increment
        out.angle_max = out.angle_min + (len(rays) - 1) * msg.angle_increment
        out.time_increment, out.scan_time = msg.time_increment, msg.scan_time
        out.range_min, out.range_max = msg.range_min, msg.range_max
        out.ranges = [float(r) for _, r in rays]
        self.pub.publish(out)


# ============ 3) D435: depth image (3D) -> 2D scan ============
class DepthToScan(Node):
    def __init__(self):
        super().__init__('depth_to_scan')
        self.declare_parameter('band_rows', 10)
        self.declare_parameter('angle_step_deg', 0.5)
        self.declare_parameter('hfov_rad', 1.5184)
        self.info = None
        self.pub = self.create_publisher(LaserScan, 'd435/scan', 10)
        self.create_subscription(CameraInfo, 'd435/camera_info',
                                 lambda m: setattr(self, 'info', m), qos_profile_sensor_data)
        self.create_subscription(Image, 'd435/depth_image', self.on_depth, qos_profile_sensor_data)

    def on_depth(self, msg):
        if msg.encoding != '32FC1':
            self.get_logger().warn(f'Unexpected depth encoding {msg.encoding}', once=True)
            return
        w, h = msg.width, msg.height
        if self.info is not None and self.info.k[0] > 0:
            fx, cx, cy = self.info.k[0], self.info.k[2], self.info.k[5]
        else:
            hfov = self.get_parameter('hfov_rad').value
            fx, cx, cy = (w / 2) / math.tan(hfov / 2), w / 2, h / 2

        depth = np.frombuffer(msg.data, dtype=np.float32).reshape(h, w).astype(np.float64)
        band = int(self.get_parameter('band_rows').value)
        r0, r1 = max(int(cy) - band, 0), min(int(cy) + band + 1, h)
        z = depth[r0:r1, :].copy()
        z[~np.isfinite(z) | (z <= 0)] = np.inf
        z_col = z.min(axis=0)

        half_fov = math.atan(cx / fx)
        step = math.radians(self.get_parameter('angle_step_deg').value)
        angles = -half_fov + step * np.arange(int(2 * half_fov / step) + 1)
        u = np.clip(np.round(cx - fx * np.tan(angles)).astype(int), 0, w - 1)
        ranges = z_col[u] / np.cos(angles)

        out = LaserScan()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'd435_link'
        out.angle_min, out.angle_max = float(angles[0]), float(angles[-1])
        out.angle_increment = step
        out.range_min, out.range_max = 0.2, 10.0
        out.ranges = [float(r) for r in ranges]
        self.pub.publish(out)


def main():
    rclpy.init()
    ex = MultiThreadedExecutor()
    for node in (UltrasonicFilter(), LidarFov(), DepthToScan()):
        ex.add_node(node)
    print('Running: ultrasonic filters, LiDAR FOV, D435 depth->scan')
    ex.spin()


if __name__ == '__main__':
    main()
