#!/usr/bin/env python3
import math
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from rclpy.duration import Duration
import numpy as np

# Imports for QoS settings
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy

def normalize_angle(angle):
    """
    Normalize an angle to the range [-π, π).
    
    This function ensures angles are always in the standard range, which is
    important when working with LiDAR data where angles can wrap around.
    For example, an angle of 3π/2 becomes -π/2.
    
    Parameters:
        angle: Input angle in radians (can be any value)
    
    Returns:
        Normalized angle in the range [-π, π)
    """
    # The formula: (angle + π) % (2π) - π
    # This shifts the angle by π, takes modulo 2π, then shifts back
    # This ensures the result is always in [-π, π)
    return (angle + np.pi) % (2.0 * np.pi) - np.pi

class AttRep(Node):
    def __init__(self):
        super().__init__('attrep')

        # Define a QoS profile with BEST_EFFORT reliability
        # QoS (Quality of Service) settings control how messages are delivered
        # BEST_EFFORT means messages may be dropped if the system is busy
        # This is appropriate for odometry data where real-time performance is more
        # important than guaranteed delivery of every message
        qos_profile = QoSProfile(
            history=QoSHistoryPolicy.KEEP_LAST,  # Keep only the last N messages
            depth=10,  # Keep the last 10 messages in the queue
            reliability=QoSReliabilityPolicy.BEST_EFFORT  # Allow message loss for speed
        )

        # Publisher for velocity commands
        self.cmd_vel_pub = self.create_publisher(TwistStamped, 'cmd_vel', 10)

        # Subscriber for odometry data with BEST_EFFORT QoS
        self.odom_sub = self.create_subscription(
            Odometry,
            'odom',
            self.callback_odom,
            qos_profile
        )

        # Initialize position variables to None
        # These will be set when we receive the first odometry message
        self.x = None   # X position in meters
        self.y = None   # Y position in meters
        self.yaw = None # Orientation angle in radians

        # Wait for the first odometry message to be received
        # This is important because we need initial position data before we can
        # calculate movements. Without this wait, the control methods would fail
        # because they depend on knowing the starting position.
        while self.x is None or self.y is None or self.yaw is None:
            # Process callbacks to receive the odometry message
            rclpy.spin_once(self, timeout_sec=0.1)
        
        # Subscriber for LiDAR scan data
        self.scan_sub = self.create_subscription(LaserScan, 'scan', self.callback_scan, qos_profile)

        # Initialize minimum distance variables for each sector
        self.front_min = None
        self.right_min = None
        self.left_min = None
        
        # Declare the forces of the robot and the weight
        self.fa = 10
        self.fr = None
        self.n = 5
        self.fc = None
        self.nearest_obstacle = None # (distance, angle) of the closest LiDAR point
        

    def callback_odom(self, msg):
        """
        Callback function that is called whenever a new odometry message is received.
        
        Odometry provides the robot's estimated position and orientation based on
        wheel encoders and other sensors. This callback updates our knowledge of
        where the robot currently is.
        
        Parameters:
            msg: Odometry message containing pose (position + orientation) information
        """
        # Extract the X coordinate from the odometry message
        # The message structure is: msg.pose.pose.position.x
        self.x = msg.pose.pose.position.x
        # Extract the Y coordinate
        self.y = msg.pose.pose.position.y
        # Extract the yaw (rotation around Z-axis) from the quaternion
        # Quaternions are used to represent 3D rotations, but we only need the yaw angle
        self.yaw = self.get_yaw_from_quaternion(msg.pose.pose.orientation)
        
        
    def callback_scan(self, data):
        """
          -  Front sector: -15° to +15°     ( -0.26 rad to +0.26 rad )
          -  Right sector: -180° to -15°    ( -3.14 rad to -0.26 rad )
          -  Left sector:  +15° to +180°    ( +0.26 rad to +3.14 rad )
        """

        # Sector boundaries in the shifted coordinate system
        front_min_angle = np.deg2rad(-15)   # -15°
        front_max_angle = np.deg2rad(15)    # +15°
        right_min_angle = -np.pi            # -180°
        right_max_angle = np.deg2rad(-15)   # -15°
        left_min_angle  = np.deg2rad(15)    # +15°
        left_max_angle  = np.pi             # +180°

        # Initialize minimum distances with sensor's maximum range
        front_min = data.range_max
        right_min = data.range_max
        left_min  = data.range_max

        # Iterate through each distance reading and calculate shifted angle
        nearest_obstacle = None
        angle = data.angle_min
        for r in data.ranges:
            # Skip invalid readings
            if not math.isfinite(r) or r == 0.0 or r < data.range_min or r > data.range_max:
                angle += data.angle_increment
                continue

            # Shift angle by +π/2 so that "front" is 0 in the code
            # LiDAR sensors typically have 0° at the back or side, so we rotate
            # the coordinate system to make the front of the robot 0°
            # shifted_angle = angle + np.pi / 2 # NOT NEEDED BECAUSE MY 0 degree is front
            shifted_angle = angle
            # Normalize to ensure the angle is in [-π, π)
            shifted_angle = normalize_angle(shifted_angle)

            # Keep the closest reading of the whole scan (used for the repulsive force)
            if nearest_obstacle is None or r < nearest_obstacle[0]:
                nearest_obstacle = (r, shifted_angle)

            # Check which sector the shifted angle belongs to
            if front_min_angle <= shifted_angle <= front_max_angle:
                # Front sector
                if r < front_min:
                    front_min = r
            elif right_min_angle <= shifted_angle < right_max_angle:
                # Right sector
                if r < right_min:
                    right_min = r
            elif left_min_angle < shifted_angle <= left_max_angle:
                # Left sector
                if r < left_min:
                    left_min = r

            angle += data.angle_increment

        # Save results for use in go_to()
        self.front_min = front_min
        self.right_min = right_min
        self.left_min  = left_min
        self.nearest_obstacle = nearest_obstacle

        ## Debug log
        #self.get_logger().info(f"1. Front: {front_min:.2f} m, Right: {right_min:.2f} m, Left: {left_min:.2f} m")
        
        # Second line of the debug log (Current coordinates of the robot in the plane)
        #self.get_logger().info(f"2. X: {self.x}, Y: {self.y}, Yaw: {self.yaw}")
        
        # Third line of the debug log specifically for the "data" table, specifially the index for the list of ranges
        #self.get_logger().info(f"3. {data.ranges}")
        
        # Fourth line of the debug log for the linear coordinates, and angular coordinates of the vector of the robot
        #self.get_logger().info(f"4. twis: {TwistStamped()}")
        
        # Fifth line of the debug log for the forces on the robot and weight
        #self.get_logger().info(f"5. Attractive: {self.fa}, Repulsive: {self.fr}, Weight: {self.n}, Resultant: {self.fc}")
        
        
        
    def get_yaw_from_quaternion(self, quaternion):
        """
        Convert quaternion to Euler angles (roll, pitch, yaw)
        Source https://automaticaddison.com/how-to-convert-a-quaternion-into-euler-angles-in-python
        For a mobile robot moving on a flat surface, we only need the yaw angle
        (rotation around the vertical Z-axis), which tells us which direction
        the robot is facing.
        
        Parameters: quaternion: Quaternion object with x, y, z, w components
        
        Returns: yaw: Rotation angle around Z-axis in radians [0 to 2π]
        """
        
        roll = math.atan2(2.0*(quaternion.w*quaternion.x + quaternion.y*quaternion.z), 1.0 - 2.0*(quaternion.x*quaternion.x + quaternion.y*quaternion.y))
        tmp = 2.0*(quaternion.w*quaternion.y - quaternion.z*quaternion.x)
        if tmp > 1.0:
            tmp = 1.0
        elif tmp < -1.0:
            tmp = -1.0
        pitch = math.asin(tmp)
        yaw = math.atan2(2.0*(quaternion.w*quaternion.z + quaternion.x*quaternion.y), 1.0 - 2.0*(quaternion.y*quaternion.y + quaternion.z*quaternion.z))
        
        return yaw
        
    def go_to(self, x_target, y_target, kp_linear = 2, kp_rotation = 2):
        """
        Use P control.
        First, rotate to correct angle.
        Then, move forward.
        Avoid if obstacle.
        
        Parameters:
            x_target, y_target: Target position
            kp_linear, kp_rotation: P control
        """
        twist_msg = TwistStamped()
        twist_msg.header.stamp = self.get_clock().now().to_msg()
        twist_msg.header.frame_id = 'odom'
        
        # Store the original x and y target coordinates of the robot
        x0 = x_target
        y0 = y_target
        
        # Go to target
        while np.sqrt((x_target - self.x)**2 + (y_target - self.y)**2) > 0.1: # 0.1 error tolerance
        
            threshold = 1.0 # minimum distance to obstacle
            step = 0.3 # distance to the temporary target [m]
            
            # Rotate first (Keep correct orientation of the robot towards the target)
            target_angle = math.atan2((y_target - self.y),( x_target - self.x))
            while abs(normalize_angle(target_angle - self.yaw)) > 0.01: # 0.01 error tolerance (less than 1 degree)
                error_rotation = normalize_angle(target_angle - self.yaw)
                twist_msg.twist.linear.x = 0.0
                twist_msg.twist.linear.y = 0.0
                twist_msg.twist.linear.z = 0.0
                twist_msg.twist.angular.x = 0.0
                twist_msg.twist.angular.y = 0.0
                twist_msg.twist.angular.z = kp_rotation*error_rotation #negative is clockwise
                # Publish the velocity command
                self.cmd_vel_pub.publish(twist_msg)
                # Process callbacks to update position from odometry
                rclpy.spin_once(self, timeout_sec=0.1)
                
                # Sixth line of the debug log for the x, and y target of the robot
                #self.get_logger().info(f"6. Target X: {x_target}, Target Y: {y_target}, Target angle: {target_angle}, Rotation corrective: {error_rotation}")
            
            # Move forward the robot when there is no obstacle for the "front" range scan
            if self.nearest_obstacle is not None and self.nearest_obstacle[0] > threshold: # no obstacle
            	# Repulsive force
            	self.fr = 0
            	# Resultant force
            	self.fc = self.fa + (self.n * self.fr)
            	error_linear = np.sqrt((x_target - self.x)**2 + (y_target - self.y)**2)
            	twist_msg.twist.linear.x = min(kp_linear*error_linear, 0.5) # move towards target (max 0.5 m/s)
            	twist_msg.twist.linear.y = 0.0
            	twist_msg.twist.linear.z = 0.0
            	twist_msg.twist.angular.x = 0.0
            	twist_msg.twist.angular.y = 0.0
            	twist_msg.twist.angular.z = 0.0
            	# Publish the velocity command
            	self.cmd_vel_pub.publish(twist_msg)
            	# Process callbacks to update position from odometry
            	rclpy.spin_once(self, timeout_sec=0.1)
                
                # Seventh line of the debug log for the linear error applied on forward movement of the robot
                #self.get_logger().info(f"7. Linear Error: {error_linear}, Forward movement X: {twist_msg.twist.linear.x}")
                
            elif self.nearest_obstacle is not None and self.nearest_obstacle[0] <= threshold: # obstacle nearby
                #end_time = self.get_clock().now() + Duration(seconds=2)
                # Repulsive force
                distance, bearing = self.nearest_obstacle
                self.fr = ((1/distance) - (1/threshold))**2
                # Attractive force split into x and y (points at the goal)
                fa_x = self.fa*math.cos(target_angle)
                fa_y = self.fa*math.sin(target_angle)
                # Repulsive force split into x and y (points away from the obstacle)
                obstacle_angle = self.yaw + bearing # LiDAR angle is relative to the robot
                fr_x = -self.fr*math.cos(obstacle_angle)
                fr_y = -self.fr*math.sin(obstacle_angle)
                # Small sideways push (towards the goal side) so the robot slides around
                # an obstacle that is straight ahead instead of getting stuck in front of it
                side_x, side_y = -fr_y, fr_x
                if side_x*fa_x + side_y*fa_y < 0:
                    side_x, side_y = -side_x, -side_y
                fr_x = fr_x + 0.5*side_x
                fr_y = fr_y + 0.5*side_y
                # Resultant force: add the x and y parts
                fc_x = fa_x + (self.n * fr_x)
                fc_y = fa_y + (self.n * fr_y)
                self.fc = math.hypot(fc_x, fc_y)
                # Angle of the resultant force
                newtarget_angle = math.atan2(fc_y, fc_x)
                # Temporary target: a short step from the robot in the direction of the resultant force
                x_target = self.x + math.cos(newtarget_angle)*step
                y_target = self.y + math.sin(newtarget_angle)*step
                # With the new coordinates for the resultant force vector, calculate the target angle for the robot based on its current position
                target_angle = math.atan2((y_target - self.y),(x_target - self.x))
                # Repeat the "Go to target" while with the new coordinates towards the resulant force vector (P control)
                while np.sqrt((x_target - self.x)**2 + (y_target - self.y)**2) > 0.1: # 0.1 error tolerance
                	while abs(normalize_angle(target_angle - self.yaw)) > 0.01: # 0.01 error tolerance (less than 1 degree)
                		error_rotation = normalize_angle(target_angle - self.yaw)
                		twist_msg.twist.linear.x = 0.0
                		twist_msg.twist.linear.y = 0.0
                		twist_msg.twist.linear.z = 0.0
                		twist_msg.twist.angular.x = 0.0
                		twist_msg.twist.angular.y = 0.0
                		twist_msg.twist.angular.z = kp_rotation*error_rotation #negative is clockwise
                		# Publish the velocity command
                		self.cmd_vel_pub.publish(twist_msg)
                		# Process callbacks to update position from odometry
                		rclpy.spin_once(self, timeout_sec=0.1)
                	error_linear = np.sqrt((x_target - self.x)**2 + (y_target - self.y)**2)
                	twist_msg.twist.linear.x = min(kp_linear*error_linear, 0.5)	# Move forward (max 0.5 m/s)
                	twist_msg.twist.linear.y = 0.0
                	twist_msg.twist.linear.z = 0.0
                	twist_msg.twist.angular.x = 0.0
                	twist_msg.twist.angular.y = 0.0
                	twist_msg.twist.angular.z = 0.0
                	# Publish the velocity command
                	self.cmd_vel_pub.publish(twist_msg)
                	# Process callbacks to update postion from odometry
                	rclpy.spin_once(self, timeout_sec=0.1)
                	'''while self.get_clock().now() < end_time:
                		twist_msg.twist.linear.x = 0.0
                		twist_msg.twist.linear.y = 0.0
                		twist_msg.twist.linear.z = 0.0
                		twist_msg.twist.angular.x = 0.0
                		twist_msg.twist.angular.y = 0.0
                		twist_msg.twist.angular.z = target_angle
                		# Publish the velocity command
                		self.cmd_vel_pub.publish(twist_msg)
                		# Process callbacks to update position from odometry
                		rclpy.spin_once(self, timeout_sec=0.1)
                	end_time = self.get_clock().now() + Duration(seconds=2)
                	while self.get_clock().now() < end_time:
                		twist_msg.twist.linear.x = 1.0 # move forward
                		twist_msg.twist.linear.y = 0.0
                		twist_msg.twist.linear.z = 0.0
                		twist_msg.twist.angular.x = 0.0
                		twist_msg.twist.angular.y = 0.0
                		twist_msg.twist.angular.z = 0.0
                		# Publish the velocity command
                		self.cmd_vel_pub.publish(twist_msg)
                		# Process callbacks to update position from odometry
                		rclpy.spin_once(self, timeout_sec=0.1)'''
                	# Eight line of the debug log for the new coordinates of the robot
                	self.get_logger().info(f"8. Target X: {x_target}, Target Y: {y_target}, Target angle: {target_angle}")
                # Resturn to the original coordinates of the robot once it has avoided the obstacle
                x_target = x0
                y_target = y0
                    
                    

        # Stop when we've reached the target distance
        self.stop()
    
    def stop(self):
        """Stop the robot by publishing zero velocities."""
        twist_msg = TwistStamped()
        twist_msg.header.stamp = self.get_clock().now().to_msg()
        twist_msg.header.frame_id = 'odom'
        twist_msg.twist.linear.x = 0.0
        twist_msg.twist.linear.y = 0.0
        twist_msg.twist.linear.z = 0.0
        twist_msg.twist.angular.x = 0.0
        twist_msg.twist.angular.y = 0.0
        twist_msg.twist.angular.z = 0.0
        self.cmd_vel_pub.publish(twist_msg)

def main(args=None):
    rclpy.init(args=args)
    attrep = AttRep()

    try:
        # Example movement: Go to x = 8.0, y = 1.0
        attrep.go_to(8.0, 1.0)

    finally:
        attrep.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
