#!/usr/bin/env python3

# Attractive-repulsive obstacle avoidance: drive to (8, 1) while avoiding the cylinders.

import math
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan


# Parameters
FA = 10.0               # size of the attractive force (constant)
N = 5.0                 # weight of the repulsive force
THRESHOLD = 1.0         # obstacles closer than this push the robot away [m]
GOAL_TOLERANCE = 0.1    # goal counts as reached within this distance [m]

KP_LINEAR = 0.5         # forward speed gain
KP_ROTATION = 1.5       # turning gain
MAX_LINEAR = 0.5        # max forward speed [m/s]
MAX_ANGULAR = 1.0       # max turning speed [rad/s]


def normalize_angle(angle):
    # Keep the angle between -pi and pi
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


class AttRep(Node):
    def __init__(self):
        super().__init__('attrep')

        # Best effort QoS for sensor data
        qos_profile = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT
        )

        self.cmd_vel_pub = self.create_publisher(TwistStamped, 'cmd_vel', 10)
        self.odom_sub = self.create_subscription(
            Odometry, 'odom', self.callback_odom, qos_profile
        )

        # Robot position and heading (updated by callback_odom)
        self.x = None
        self.y = None
        self.yaw = None

        # Get the robot's starting position
        while self.x is None:
            rclpy.spin_once(self, timeout_sec=0.1)

        self.scan_sub = self.create_subscription(
            LaserScan, 'scan', self.callback_scan, qos_profile
        )

        # Closest obstacle as (distance, angle), updated by callback_scan
        self.nearest_obstacle = None

    def callback_odom(self, msg):
        # Save the robot's position and heading (yaw from the quaternion)
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y

        q = msg.pose.pose.orientation
        self.yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

    def callback_scan(self, data):
        # Find the closest object detected by the LiDAR
        nearest = None
        angle = data.angle_min

        for r in data.ranges:
            if math.isfinite(r) and data.range_min <= r <= data.range_max and r > 0.0:
                if nearest is None or r < nearest[0]:
                    nearest = (r, normalize_angle(angle))

            angle += data.angle_increment

        self.nearest_obstacle = nearest

    def go_to(self, x_goal, y_goal):
        # Drive to the goal; forces are recalculated every loop
        twist_msg = TwistStamped()
        twist_msg.header.frame_id = 'odom'

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)

            # Distance between the robot and the goal
            dx = x_goal - self.x
            dy = y_goal - self.y
            distance_to_goal = math.hypot(dx, dy)

            if distance_to_goal <= GOAL_TOLERANCE:
                break

            # Wait for the first LiDAR scan
            if self.nearest_obstacle is None:
                continue

            # Force pulling the robot towards the goal
            goal_angle = math.atan2(dy, dx)
            fa_x = FA * math.cos(goal_angle)
            fa_y = FA * math.sin(goal_angle)

            # Force pushing the robot away from obstacles
            distance, bearing = self.nearest_obstacle

            if distance <= THRESHOLD:
                fr = (1.0 / distance - 1.0 / THRESHOLD) ** 2
                obstacle_angle = self.yaw + bearing   # robot frame to world frame

                fr_x = -fr * math.cos(obstacle_angle)
                fr_y = -fr * math.sin(obstacle_angle)
            else:
                fr_x = 0.0
                fr_y = 0.0

            # Combine the two forces
            fc_x = fa_x + N * fr_x
            fc_y = fa_y + N * fr_y

            # Temporary target at the tip of the resultant force
            temp_x = self.x + fc_x
            temp_y = self.y + fc_y

            target_angle = math.atan2(temp_y - self.y, temp_x - self.x)

            # Work out how much the robot needs to turn
            error_rotation = normalize_angle(target_angle - self.yaw)

            angular = max(
                -MAX_ANGULAR,
                min(MAX_ANGULAR, KP_ROTATION * error_rotation)
            )

            # Set the forward speed
            linear = min(KP_LINEAR * distance_to_goal, MAX_LINEAR)
            linear *= max(0.0, math.cos(error_rotation))   # slow down on sharp turns

            # Send the command to the robot
            twist_msg.header.stamp = self.get_clock().now().to_msg()
            twist_msg.twist.linear.x = linear
            twist_msg.twist.angular.z = angular

            self.cmd_vel_pub.publish(twist_msg)

        self.stop()
        self.get_logger().info('Goal reached')

    def stop(self):
        # Send zero velocity to stop the robot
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
