#!/usr/bin/env python3
# Attractive-repulsive obstacle avoidance: drive to (8, 1) around the cylinders.

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


# ---------------- Settings ----------------
FA = 10.0           # attractive force (constant)
N = 5.0             # weight of the repulsive force
THRESHOLD = 1.0     # obstacles closer than this push the robot away [m]
GOAL_TOLERANCE = 0.1    # goal reached within this distance [m]
KP_LINEAR = 0.5     # forward speed gain
KP_ROTATION = 1.5   # turning gain
MAX_LINEAR = 0.5    # max forward speed [m/s]
MAX_ANGULAR = 1.0   # max turning speed [rad/s]


def normalize_angle(angle):
    """Keep an angle between -pi and pi."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class AttRep(Node):
    def __init__(self):
        super().__init__('attrep')

        # Sensor data: newest message matters most
        qos_profile = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
        )

        self.cmd_vel_pub = self.create_publisher(TwistStamped, 'cmd_vel', 10)
        self.odom_sub = self.create_subscription(Odometry, 'odom', self.callback_odom, qos_profile)

        # Robot position, set by callback_odom
        self.x = None
        self.y = None
        self.yaw = None

        # Wait for the first position reading
        while self.x is None:
            rclpy.spin_once(self, timeout_sec=0.1)

        self.scan_sub = self.create_subscription(LaserScan, 'scan', self.callback_scan, qos_profile)

        # Closest obstacle point (distance, angle), set by callback_scan
        self.nearest_obstacle = None

    # ---------------- Sensor callbacks ----------------
    def callback_odom(self, msg):
        """Save the robot's position and heading."""
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        self.yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                              1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def callback_scan(self, data):
        """Find the closest obstacle point in the whole LiDAR scan."""
        nearest = None
        angle = data.angle_min

        for r in data.ranges:
            # Ignore bad readings
            valid = math.isfinite(r) and data.range_min <= r <= data.range_max and r > 0.0
            if valid and (nearest is None or r < nearest[0]):
                nearest = (r, normalize_angle(angle))
            angle += data.angle_increment

        self.nearest_obstacle = nearest

    # ---------------- Motion ----------------
    def go_to(self, x_goal, y_goal):
        """Drive to the goal, avoiding obstacles. Forces are recalculated every loop."""
        twist_msg = TwistStamped()
        twist_msg.header.frame_id = 'odom'

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)

            dx = x_goal - self.x
            dy = y_goal - self.y
            distance_to_goal = math.hypot(dx, dy)

            if distance_to_goal <= GOAL_TOLERANCE:
                break
            if self.nearest_obstacle is None:   # no scan yet
                continue

            # 1. Attractive force: points at the goal
            goal_angle = math.atan2(dy, dx)
            fa_x = FA * math.cos(goal_angle)
            fa_y = FA * math.sin(goal_angle)

            # 2. Repulsive force: points away from the closest obstacle
            distance, bearing = self.nearest_obstacle
            if distance <= THRESHOLD:
                fr = (1.0 / distance - 1.0 / THRESHOLD) ** 2
                obstacle_angle = self.yaw + bearing      # robot frame -> world frame
                fr_x = -fr * math.cos(obstacle_angle)
                fr_y = -fr * math.sin(obstacle_angle)
            else:
                fr_x = 0.0
                fr_y = 0.0

            # 3. Resultant force: add the x and y parts
            fc_x = fa_x + N * fr_x
            fc_y = fa_y + N * fr_y

            # 4. Temporary target = tip of the resultant force
            temp_x = self.x + fc_x
            temp_y = self.y + fc_y
            target_angle = math.atan2(temp_y - self.y, temp_x - self.x)

            # 5. P control: turn and drive at the same time
            error_rotation = normalize_angle(target_angle - self.yaw)
            angular = max(-MAX_ANGULAR, min(MAX_ANGULAR, KP_ROTATION * error_rotation))

            linear = min(KP_LINEAR * distance_to_goal, MAX_LINEAR)
            linear *= max(0.0, math.cos(error_rotation))   # slow down on sharp turns

            twist_msg.header.stamp = self.get_clock().now().to_msg()
            twist_msg.twist.linear.x = linear
            twist_msg.twist.angular.z = angular
            self.cmd_vel_pub.publish(twist_msg)

            # Debug
            #self.get_logger().info(f"Fc=({fc_x:.2f}, {fc_y:.2f})  target=({temp_x:.2f}, {temp_y:.2f})")

        self.stop()
        self.get_logger().info('Goal reached')

    def stop(self):
        """Stop the robot."""
        twist_msg = TwistStamped()
        twist_msg.header.stamp = self.get_clock().now().to_msg()
        twist_msg.header.frame_id = 'odom'
        self.cmd_vel_pub.publish(twist_msg)


def main(args=None):
    rclpy.init(args=args)
    attrep = AttRep()

    try:
        attrep.go_to(8.0, 1.0)
    finally:
        attrep.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
