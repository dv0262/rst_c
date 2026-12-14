#!/usr/bin/env python3


import csv
import math
import os
import time

import numpy as np
import rclpy
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import LaserScan


# =============================================================================
# Default parameters (each one can be overridden with --ros-args -p name:=value)
# =============================================================================
DEFAULT_PARAMETERS = {
    # Goal position in the odom frame [m]
    'goal_x': 8.0,
    'goal_y': 1.0,
    'goal_tolerance': 0.10,       # distance at which the goal counts as reached [m]

    # Force model
    'attract_gain': 1.0,          # magnitude of the (constant) attractive force
    'threshold': 1.0,             # obstacles closer than this repel the robot [m]
    'eta': 0.60,                  # weight of the repulsive force
    'tangential_gain': 0.5,       # sideways push relative to |F_r| (0 = pure method)

    # P controller and speed limits
    'kp_linear': 0.5,             # forward speed gain [1/s]
    'kp_angular': 1.5,            # turning speed gain [1/s]
    'max_linear': 0.5,            # forward speed limit [m/s]
    'max_angular': 1.0,           # turning speed limit [rad/s]

    # Safety and logging
    'timeout': 120.0,             # give up if the goal is not reached in this time [s]
    'log_dir': os.path.expanduser('~/wsb411/run_logs'),
}


# =============================================================================
# Helper functions (pure maths, no ROS - easy to test and to explain)
# =============================================================================
def normalize_angle(angle):
    """Wrap an angle to the range [-pi, pi)."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def yaw_from_quaternion(q):
    """
    Extract the yaw angle (rotation about the vertical z-axis) from a quaternion.
    Roll and pitch are not needed for a robot moving on flat ground.
    """
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def find_nearest_point(ranges, angle_min, angle_increment, range_min, range_max):
    """
    Search all LiDAR readings for the closest valid point.

    Invalid readings (inf, nan, zero, or outside the sensor's range) are ignored.

    Returns:
        (distance, bearing) of the nearest point, with bearing in the robot frame
        (0 = straight ahead, positive = to the left), or None if no reading is valid.
    """
    ranges = np.asarray(ranges, dtype=float)
    angles = angle_min + angle_increment * np.arange(len(ranges))

    valid = np.isfinite(ranges) & (ranges > 0.0) & (ranges >= range_min) & (ranges <= range_max)
    if not np.any(valid):
        return None

    valid_ranges = ranges[valid]
    index = int(np.argmin(valid_ranges))
    distance = float(valid_ranges[index])
    bearing = normalize_angle(float(angles[valid][index]))
    return distance, bearing


def compute_forces(x, y, yaw, goal_x, goal_y, nearest_point, params):
    """
    Compute the attractive, repulsive and combined force vectors (odom frame).

    Parameters:
        x, y, yaw      : current robot pose in the odom frame
        goal_x, goal_y : goal position in the odom frame
        nearest_point  : (distance, bearing) from find_nearest_point(), or None
        params         : dictionary of tuning parameters

    Returns:
        f_attract, f_repulse, f_combined (numpy arrays [Fx, Fy]) and the
        obstacle distance used (inf if no obstacle is within the threshold).
    """
    # --- Attractive force: constant magnitude, pointing at the goal ----------
    to_goal = np.array([goal_x - x, goal_y - y])
    distance_to_goal = np.linalg.norm(to_goal)
    if distance_to_goal > 1e-9:
        f_attract = params['attract_gain'] * to_goal / distance_to_goal
    else:
        f_attract = np.zeros(2)

    # --- Repulsive force: from the nearest obstacle point towards the robot --
    f_repulse = np.zeros(2)
    obstacle_distance = math.inf

    if nearest_point is not None:
        distance, bearing = nearest_point
        threshold = params['threshold']

        if distance <= threshold:
            obstacle_distance = distance
            magnitude = (1.0 / distance - 1.0 / threshold) ** 2

            # The LiDAR bearing is relative to the robot's heading, so add the
            # robot's yaw to express the obstacle direction in the odom frame.
            obstacle_direction = yaw + bearing
            away_from_obstacle = -np.array([math.cos(obstacle_direction),
                                            math.sin(obstacle_direction)])
            f_repulse = magnitude * away_from_obstacle

            # --- Tangential force: slide around the obstacle ------------------
            # Perpendicular to F_r, choosing the side that points more towards
            # the goal. Prevents the robot stalling when F_a and F_r cancel out.
            if params['tangential_gain'] > 0.0:
                perpendicular = np.array([-away_from_obstacle[1], away_from_obstacle[0]])
                if np.dot(perpendicular, f_attract) < 0.0:
                    perpendicular = -perpendicular
                f_repulse = f_repulse + params['tangential_gain'] * magnitude * perpendicular

    # --- Combined force: weighted sum ----------------------------------------
    f_combined = f_attract + params['eta'] * f_repulse
    return f_attract, f_repulse, f_combined, obstacle_distance


def compute_velocity(yaw, f_combined, distance_to_goal, params):
    """
    P control towards the temporary target at the tip of the combined force.

    The robot turns and drives at the same time. Forward speed is reduced by
    cos(heading error), so the robot slows down for sharp turns and turns on
    the spot only when the temporary target is behind it.

    Returns:
        (linear_velocity, angular_velocity, heading_error)
    """
    target_heading = math.atan2(f_combined[1], f_combined[0])
    heading_error = normalize_angle(target_heading - yaw)

    angular = params['kp_angular'] * heading_error
    angular = max(-params['max_angular'], min(params['max_angular'], angular))

    linear = min(params['kp_linear'] * distance_to_goal, params['max_linear'])
    linear *= max(0.0, math.cos(heading_error))

    return linear, angular, heading_error


# =============================================================================
# ROS2 node
# =============================================================================
class MyAttractRepulse(Node):
    def __init__(self):
        super().__init__('my_attract_repulse')

        # ---- Parameters -----------------------------------------------------
        for name, default in DEFAULT_PARAMETERS.items():
            self.declare_parameter(name, default)
        self.params = {name: self.get_parameter(name).value for name in DEFAULT_PARAMETERS}
        self.get_logger().info(f'Parameters: {self.params}')

        # ---- Publisher and subscribers ---------------------------------------
        # BEST_EFFORT QoS: sensor data, where the newest message matters most
        sensor_qos = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10,
            reliability=QoSReliabilityPolicy.BEST_EFFORT,
        )
        self.cmd_vel_pub = self.create_publisher(TwistStamped, 'cmd_vel', 10)
        self.odom_sub = self.create_subscription(Odometry, 'odom', self.callback_odom, sensor_qos)
        self.scan_sub = self.create_subscription(LaserScan, 'scan', self.callback_scan, sensor_qos)

        # ---- State, filled in by the callbacks -------------------------------
        self.x = None
        self.y = None
        self.yaw = None
        self.nearest_point = None     # (distance, bearing) of the closest LiDAR point
        self.scan_received = False

        # Wait until both odometry and LiDAR data have arrived
        while rclpy.ok() and (self.x is None or not self.scan_received):
            rclpy.spin_once(self, timeout_sec=0.1)
        self.get_logger().info(f'Ready. Start pose: ({self.x:.2f}, {self.y:.2f})')

    # -------------------------------------------------------------------------
    # Callbacks
    # -------------------------------------------------------------------------
    def callback_odom(self, msg):
        """Store the robot's current position and heading."""
        self.x = msg.pose.pose.position.x
        self.y = msg.pose.pose.position.y
        self.yaw = yaw_from_quaternion(msg.pose.pose.orientation)

    def callback_scan(self, msg):
        """Store the distance and bearing of the nearest LiDAR point."""
        self.nearest_point = find_nearest_point(
            msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min, msg.range_max)
        self.scan_received = True

    # -------------------------------------------------------------------------
    # Motion
    # -------------------------------------------------------------------------
    def go_to(self, x_target, y_target):
        """Drive to (x_target, y_target) using the attractive-repulsive force method."""
        log_file, log_writer = self.open_log()

        start_time = time.monotonic()
        path_length = 0.0
        min_clearance = math.inf
        last_x, last_y = self.x, self.y
        reached = False

        while rclpy.ok():
            rclpy.spin_once(self, timeout_sec=0.05)

            elapsed = time.monotonic() - start_time
            distance_to_goal = math.hypot(x_target - self.x, y_target - self.y)

            # ---- Stop conditions -------------------------------------------
            if distance_to_goal <= self.params['goal_tolerance']:
                reached = True
                break
            if elapsed > self.params['timeout']:
                self.get_logger().warn('Timeout - goal not reached')
                break

            # ---- Forces and velocity command ---------------------------------
            f_attract, f_repulse, f_combined, obstacle_distance = compute_forces(
                self.x, self.y, self.yaw, x_target, y_target, self.nearest_point, self.params)
            linear, angular, heading_error = compute_velocity(
                self.yaw, f_combined, distance_to_goal, self.params)
            self.publish_velocity(linear, angular)

            # ---- Metrics ---------------------------------------------------
            path_length += math.hypot(self.x - last_x, self.y - last_y)
            last_x, last_y = self.x, self.y
            if self.nearest_point is not None:
                min_clearance = min(min_clearance, self.nearest_point[0])

            log_writer.writerow([
                f'{elapsed:.3f}', f'{self.x:.4f}', f'{self.y:.4f}', f'{self.yaw:.4f}',
                f'{self.nearest_point[0]:.4f}' if self.nearest_point else '',
                f'{f_attract[0]:.4f}', f'{f_attract[1]:.4f}',
                f'{f_repulse[0]:.4f}', f'{f_repulse[1]:.4f}',
                f'{f_combined[0]:.4f}', f'{f_combined[1]:.4f}',
                f'{heading_error:.4f}', f'{linear:.4f}', f'{angular:.4f}',
            ])

        self.stop()
        log_file.close()

        # ---- Summary for the report ------------------------------------------
        elapsed = time.monotonic() - start_time
        straight_line = math.hypot(x_target, y_target)
        self.get_logger().info(
            f'{"GOAL REACHED" if reached else "STOPPED"} | time {elapsed:.1f} s | '
            f'path {path_length:.2f} m (straight line {straight_line:.2f} m) | '
            f'closest obstacle {min_clearance:.3f} m | log: {log_file.name}')

    def publish_velocity(self, linear, angular):
        """Send a forward speed [m/s] and turning rate [rad/s] to the robot."""
        twist_msg = TwistStamped()
        twist_msg.header.stamp = self.get_clock().now().to_msg()
        twist_msg.header.frame_id = 'odom'
        twist_msg.twist.linear.x = float(linear)
        twist_msg.twist.angular.z = float(angular)
        self.cmd_vel_pub.publish(twist_msg)

    def stop(self):
        """Stop the robot by publishing zero velocities."""
        self.publish_velocity(0.0, 0.0)

    # -------------------------------------------------------------------------
    # Logging
    # -------------------------------------------------------------------------
    def open_log(self):
        """Create a CSV log named after the run time and the main parameters."""
        os.makedirs(self.params['log_dir'], exist_ok=True)
        name = (f"run_{time.strftime('%Y%m%d_%H%M%S')}"
                f"_eta{self.params['eta']}_th{self.params['threshold']}"
                f"_tg{self.params['tangential_gain']}.csv")
        log_file = open(os.path.join(self.params['log_dir'], name), 'w', newline='')
        writer = csv.writer(log_file)
        writer.writerow(['t', 'x', 'y', 'yaw', 'nearest_dist',
                         'fa_x', 'fa_y', 'fr_x', 'fr_y', 'fc_x', 'fc_y',
                         'heading_error', 'cmd_linear', 'cmd_angular'])
        return log_file, writer


def main(args=None):
    rclpy.init(args=args)
    my_attract_repulse = MyAttractRepulse()

    try:
        my_attract_repulse.go_to(my_attract_repulse.params['goal_x'],
                                 my_attract_repulse.params['goal_y'])
    except KeyboardInterrupt:
        pass
    finally:
        try:
            my_attract_repulse.stop()      # make sure the robot is left stationary
        except Exception:
            pass
        my_attract_repulse.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
