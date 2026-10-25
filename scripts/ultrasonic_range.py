
import math
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan, Range

SENSORS = ['ultrasonic_left', 'ultrasonic_right']


class UltrasonicRange(Node):
    def __init__(self):
        super().__init__('ultrasonic_range')
        self.pubs = {}
        for name in SENSORS:
            self.pubs[name] = self.create_publisher(Range, f'{name}/range', 10)
            self.create_subscription(
                LaserScan, f'{name}/scan',
                lambda scan, n=name: self.callback(scan, n), 10)

    def callback(self, scan, name):
        valid = [r for r in scan.ranges
                 if math.isfinite(r) and scan.range_min <= r <= scan.range_max]
        msg = Range()
        msg.header.stamp = scan.header.stamp
        msg.header.frame_id = f'{name}_link'
        msg.radiation_type = Range.ULTRASOUND
        msg.field_of_view = 0.26
        msg.min_range = scan.range_min
        msg.max_range = scan.range_max
        msg.range = min(valid) if valid else math.inf  # closest echo wins
        self.pubs[name].publish(msg)


def main():
    rclpy.init()
    rclpy.spin(UltrasonicRange())


if __name__ == '__main__':
    main()
