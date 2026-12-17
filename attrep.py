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

# Speed limits so the P control never asks for more than the robot can do
MAX_LINEAR  = 0.5   # m/s
MAX_ANGULAR = 1.5   # rad/s
SIDE_PUSH   = 0.5   # sideways push (fraction of Fr) towards the side with more space
SIDE_GAP    = 0.6   # while going round an obstacle, only turn back towards it if it is further than this [m]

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

        # Performance metrics for the report (path length and closest obstacle distance)
        self.path_length = 0.0          # Distance travelled, summed from odometry [m]
        self.min_clearance = math.inf   # Closest valid LiDAR reading during the run [m]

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
        self.left_min  = None
        self.nearest_obstacle = None  # (distance, angle) of the closest LiDAR point
        
        # Declare the forces of the robot and the weight
        self.fa = 10	# Attractive force
        self.fr = None	# Repulsive force
        self.n  = 10	# Weight of the repulsive force
        self.fc = None	# Resultant force
        

    def callback_odom(self, msg):
        """
        Callback function that is called whenever a new odometry message is received.
        
        Odometry provides the robot's estimated position and orientation based on
        wheel encoders and other sensors. This callback updates our knowledge of
        where the robot currently is.
        
        Parameters:
            msg: Odometry message containing pose (position + orientation) information
        """
        # Add the distance moved since the last odometry message to the path length
        if self.x is not None:
            self.path_length += math.hypot(msg.pose.pose.position.x - self.x,
                                           msg.pose.pose.position.y - self.y)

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
        right_min_angle = np.deg2rad(-130)  # -130°
        right_max_angle = np.deg2rad(-15)   # -15° (no gap next to the front sector)
        left_min_angle  = np.deg2rad(15)    # +15°
        left_max_angle  = np.deg2rad(130)   # +130°

        # Initialize minimum distances with sensor's maximum range
        front_min = data.range_max
        right_min = data.range_max
        left_min  = data.range_max

        # Iterate through each distance reading and calculate shifted angle
        nearest_obstacle = None
        angle = data.angle_min
        for r in data.ranges:
            # Skip invalid readings (zero, inf, nan or out of range)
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

            # Closest reading of the whole scan (used for the repulsive force direction)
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

        # Record the closest obstacle distance seen during the run
        if nearest_obstacle is not None:
            self.min_clearance = min(self.min_clearance, nearest_obstacle[0])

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
        
    # Gains chosen from the 168-run tuning study: fastest pair with clearance above 0.15 m
    def go_to(self, x_target, y_target, kp_linear = 2.0, kp_rotation = 4.0):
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

        # Start the run timer and reset the metrics (uses sim time if use_sim_time is set)
        start_time = self.get_clock().now()
        self.path_length = 0.0
        self.min_clearance = math.inf
        
        # Go to target
        while np.sqrt((x_target - self.x)**2 + (y_target - self.y)**2) > 0.1: # 0.1 error tolerance
        
            threshold = 1.0 # minimum distance to obstacle
            
            # Rotate first (Keep correct orientation of the robot towards the target)
            target_angle = math.atan2((y_target - self.y),(x_target - self.x))
            while abs(normalize_angle(target_angle - self.yaw)) > 0.01: # 0.01 error tolerance (less than 1 degree)
            	error_rotation = normalize_angle(target_angle - self.yaw)
            	twist_msg.twist.linear.x  = 0.0
            	twist_msg.twist.linear.y  = 0.0
            	twist_msg.twist.linear.z  = 0.0
            	twist_msg.twist.angular.x = 0.0
            	twist_msg.twist.angular.y = 0.0
            	twist_msg.twist.angular.z = max(-MAX_ANGULAR, min(MAX_ANGULAR, kp_rotation*error_rotation)) #negative is clockwise
            	# Publish the velocity command
            	self.cmd_vel_pub.publish(twist_msg)
            	# Process callbacks to update position from odometry
            	rclpy.spin_once(self, timeout_sec=0.1)
            	# Sixth line of the debug log for the x, and y target of the robot
            	#self.get_logger().info(f"6. Target X: {x_target}, Target Y: {y_target}, Target angle: {target_angle}, Rotation corrective: {error_rotation}")
            
            # Move forward the robot when there is no obstacle for the "front" range scan
            if self.front_min is not None and self.front_min > threshold: # no obstacle
            	# Repulsive force
            	self.fr = 0	# Zero in case no obstacle is present
            	
            	# Resultant force. Formula was taken from presentation "Lab 3 Advanced Obstacle Avoidance with Coursework 1 info" on LEARN page
            	self.fc = self.fa + (self.n * self.fr)
            	
            	error_linear = np.sqrt((x_target - self.x)**2 + (y_target - self.y)**2)
            	twist_msg.twist.linear.x = min(kp_linear*error_linear, MAX_LINEAR) # move towards target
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
                
            # If the robot has detected an obstacle initializes the obstacle dodge process
            elif self.front_min is not None and self.front_min <= threshold and self.nearest_obstacle is not None: # obstacle in front
                # Repulsive force is calculated based on equation presented in "Lab 3 Advanced Obstacle Avoidance with Coursework 1 info" on LEARN page
                # Its size uses the distance to the closest LiDAR point
                distance, bearing = self.nearest_obstacle
                self.fr = ((1/distance) - (1/threshold))**2
                
                # Attractive force split into x and y (points at the target, fixed frame)
                fa_x = self.fa*math.cos(target_angle)
                fa_y = self.fa*math.sin(target_angle)
                
                # Repulsive force split into x and y (points away from the obstacle, fixed frame)
                obstacle_angle = self.yaw + bearing	# LiDAR angle is measured from the robot's front
                fr_x = -self.fr*math.cos(obstacle_angle)
                fr_y = -self.fr*math.sin(obstacle_angle)
                
                # Robot compares distance between its two sides and pushes sideways towards the side with more space
                # (stops the robot getting stuck when the obstacle is straight ahead and Fa and Fr cancel out)
                # If obstacle is at the right side, push to the left (anti-clockwise)
                if self.left_min > self.right_min:
                	side_angle = self.yaw + math.pi/2
                # If obstacle is at the left side (or both sides are equal), push to the right (clockwise)
                else:
                	side_angle = self.yaw - math.pi/2
                fr_x = fr_x + SIDE_PUSH*self.fr*math.cos(side_angle)
                fr_y = fr_y + SIDE_PUSH*self.fr*math.sin(side_angle)
                
                # Resultant force: add the x and y parts (vector sum)
                fc_x = fa_x + (self.n * fr_x)
                fc_y = fa_y + (self.n * fr_y)
                self.fc = math.hypot(fc_x, fc_y)
                
                # Angle of the resultant force vector (fixed frame)
                newtarget_angle = math.atan2(fc_y, fc_x)
                
                # Temporary target at the tip of the resultant force vector, measured from the robot
                x_target = self.x + fc_x
                y_target = self.y + fc_y
                
                # With the new coordinates for the resultant force vector, calculate the target angle for the robot
                target_angle = math.atan2((y_target - self.y),(x_target - self.x))
                
                # Which way the robot has to turn to face the resultant force (positive = anti-clockwise)
                turn_direction = normalize_angle(target_angle - self.yaw)
                
                '''
                Obstacle avoidance sequence
                Based on the direction that the robot will rotate, use the left or right side of the robot for reference of the distance between the robot and the obstacle
                '''
                # If the robot turns anti-clockwise, the obstacle ends up on its right: use right side of the robot as reference
                if turn_direction > 0:
                	# Change the orientation of the robot to point towards the resultant force vector
                	while abs(normalize_angle(target_angle - self.yaw)) > 0.01:	# 0.01 error tolerance (less than 1 degree)
                		error_rotation = normalize_angle(target_angle - self.yaw)
                		twist_msg.twist.linear.x = 0.0
                		twist_msg.twist.linear.y = 0.0
                		twist_msg.twist.linear.z = 0.0
                		twist_msg.twist.angular.x = 0.0
                		twist_msg.twist.angular.y = 0.0
                		twist_msg.twist.angular.z = max(-MAX_ANGULAR, min(MAX_ANGULAR, kp_rotation*error_rotation))	# Positive, rotates anti-clockwise
                		# Publish the velocity command
                		self.cmd_vel_pub.publish(twist_msg)
                		# Process callbacks to update position from odometry
                		rclpy.spin_once(self, timeout_sec=0.1)
                		
                	# If the obstacle is not beside the robot yet, first move forward a little along the resultant force
                	# (otherwise the robot would stay still and the loop would never move it)
                	if self.right_min >= 1.0:
                		end_time = self.get_clock().now() + Duration(seconds=0.6)
                		while self.get_clock().now() < end_time:
                			# Slow down when the obstacle is close in front
                			twist_msg.twist.linear.x = max(0.0, min(MAX_LINEAR, kp_linear*(self.front_min - 0.3)))
                			twist_msg.twist.angular.z = 0.0
                			self.cmd_vel_pub.publish(twist_msg)
                			rclpy.spin_once(self, timeout_sec=0.1)
                	
                	# Keep the robot close to the obstacle, to rotate arround the obstacle while avoiding it
                	while self.right_min < 1.0:
                		# Move forward for 0.6 seconds to avoid collision with the obstacle
                		end_time = self.get_clock().now() + Duration(seconds=0.6)
                		while self.get_clock().now() < end_time:
                			# Calculate how much has the robot rotated around the obstacle based on the difference between the target_angle and the robot's current orientation
                			turn_magnitude = normalize_angle(target_angle - self.yaw)
                			'''
                			Assign linear speed based on: 
                			Difference between 1.0 (Maximum distance the robot should have from the obstacle) and the magnitude of rotation of the robot 
                			(The more the robot has rotated, less speed to avoid collision with the obstacle)
                			And the addition of the robot's current distance from the obstacle to avoid the robot gets too far from the obstacle
                			(The more distance between the robot and the obstacle, greater speed addition)
                			Use of kp_linear for tune the linear speed
                			'''
                			twist_msg.twist.linear.x = max(0.0, min(MAX_LINEAR, kp_linear*(1.0 - turn_magnitude + self.right_min), kp_linear*(self.front_min - 0.3), kp_linear*(self.right_min - 0.25)))	# slower if the obstacle is close in front or beside		# Total linear speed of the robot
                			twist_msg.twist.linear.y = 0.0
                			twist_msg.twist.linear.z = 0.0
                			twist_msg.twist.angular.x = 0.0
                			twist_msg.twist.angular.y = 0.0
                			twist_msg.twist.angular.z = 0.0
                			# Publish the velocity command
                			self.cmd_vel_pub.publish(twist_msg)
                			# Process callbacks to update position from odometry
                			rclpy.spin_once(self, timeout_sec=0.1)
                		
                		# Rotate the robot to the right for 0.2 seconds to avoid collision with the obstacle
                		end_time = self.get_clock().now() + Duration(seconds=0.2)
                		while self.get_clock().now() < end_time:
                			# Calculate how much has the robot rotated around the obstacle based on the difference between the target_angle and the robot's current orientation
                			turn_magnitude = normalize_angle(target_angle - self.yaw)
                			'''
                			Assign angular speed using the same calculation that was used for linear speed:
                			Difference between 1.0 (Maximum distance the robot should have from the obstacle) and the magnitude of rotation of the robot
                			(The more the robot has rotated, less speed to avoid collision with the obstacle)
                			And the addition of the robot's current distance from the obstacle to avoid the robot gets too far from the obstacle
                			(The more distance between the robot and the obstacle, greater speed addition)
                			Use of kp_rotation for tune the angular speed
                			'''
                			twist_msg.twist.linear.x = 0.0
                			twist_msg.twist.linear.y = 0.0
                			twist_msg.twist.linear.z = 0.0
                			twist_msg.twist.angular.x = 0.0
                			twist_msg.twist.angular.y = 0.0
                			# Obstacle still in front: turn away from it (anti-clockwise)
                			if self.front_min < threshold:
                				twist_msg.twist.angular.z = MAX_ANGULAR
                			# Obstacle beside the robot but not too close: turn back towards it to go round it
                			elif self.right_min > SIDE_GAP:
                				twist_msg.twist.angular.z = -1*max(0.0, min(MAX_ANGULAR, kp_rotation*(1.0 - turn_magnitude + self.right_min)))
                			# Too close: turn away from it a little (anti-clockwise)
                			else:
                				twist_msg.twist.angular.z = 0.5*MAX_ANGULAR	# Total angular speed of the robot
                			# Publish the velocity command
                			self.cmd_vel_pub.publish(twist_msg)
                			# Process callbacks to update position from odometry
                			rclpy.spin_once(self, timeout_sec=0.1)
                			
                # If the robot turns clockwise, the obstacle ends up on its left: use left side of the robot as reference
                else:
                	# Change the orientation of the robot to point towards the resultant force vector
                	while abs(normalize_angle(target_angle - self.yaw)) > 0.01:	# 0.01 error tolerance (less than 1 degree)
                		error_rotation = normalize_angle(target_angle - self.yaw)
                		twist_msg.twist.linear.x = 0.0
                		twist_msg.twist.linear.y = 0.0
                		twist_msg.twist.linear.z = 0.0
                		twist_msg.twist.angular.x = 0.0
                		twist_msg.twist.angular.y = 0.0
                		twist_msg.twist.angular.z = max(-MAX_ANGULAR, min(MAX_ANGULAR, kp_rotation*error_rotation))	# Negative, rotates clockwise
                		self.cmd_vel_pub.publish(twist_msg)
                		rclpy.spin_once(self, timeout_sec=0.1)
                		
                	# If the obstacle is not beside the robot yet, first move forward a little along the resultant force
                	# (otherwise the robot would stay still and the loop would never move it)
                	if self.left_min >= 1.0:
                		end_time = self.get_clock().now() + Duration(seconds=0.6)
                		while self.get_clock().now() < end_time:
                			# Slow down when the obstacle is close in front
                			twist_msg.twist.linear.x = max(0.0, min(MAX_LINEAR, kp_linear*(self.front_min - 0.3)))
                			twist_msg.twist.angular.z = 0.0
                			self.cmd_vel_pub.publish(twist_msg)
                			rclpy.spin_once(self, timeout_sec=0.1)
                	
                	# Keep the robot close to the obstacle, to rotate arround the obstacle while avoiding it
                	while self.left_min < 1.0:
                		# Move forward for 0.6 seconds to avoid collision with the obstacle
                		end_time = self.get_clock().now() + Duration(seconds=0.6)
                		while self.get_clock().now() < end_time:
                			# Calculate how much has the robot rotated around the obstacle based on the difference between the target_angle and the robot's current orientation
                			# The magnitude of the rotation is calculated based on the negative y coordinate, and the calculation only requires the magnitude of the rotation
                			turn_magnitude = normalize_angle(self.yaw - target_angle)
                			'''
                			Assign linear speed based on:
                			Difference between 1.0 (Maximum distance the robot should have from the obstacle) and the magnitude of rotation of the robot
                			(The more the robot has rotated, less speed to avoid collision with the obstacle)
                			And the addition of the robot's current distance from the obstacle to avoid the robot gets too far from the obstacle
                			(The more distance between the robot and the obstacle, greater speed addition)
                			Use of kp_linear for tune the linear speed
                			'''
                			twist_msg.twist.linear.x = max(0.0, min(MAX_LINEAR, kp_linear*(1.0 - turn_magnitude + self.left_min), kp_linear*(self.front_min - 0.3), kp_linear*(self.left_min - 0.25)))	# slower if the obstacle is close in front or beside		# Total linear speed of the robot
                			twist_msg.twist.linear.y = 0.0
                			twist_msg.twist.linear.z = 0.0
                			twist_msg.twist.angular.x = 0.0
                			twist_msg.twist.angular.y = 0.0
                			twist_msg.twist.angular.z = 0.0
                			# Publish the velocity command
                			self.cmd_vel_pub.publish(twist_msg)
                			# Process callbacks to update position from odometry
                			rclpy.spin_once(self, timeout_sec=0.1)
                			
                		# Rotate the robot to the left for 0.2 seconds to avoid collision with the obstacle
                		end_time = self.get_clock().now() + Duration(seconds=0.2)
                		while self.get_clock().now() < end_time:
                			# Calculate how much has the robot rotated around the obstacle based on the difference between the target_angle and the robot's current orientation
                			turn_magnitude = normalize_angle(self.yaw - target_angle)
                			'''
                			Assign angular speed using the same calculation that was used for linear speed:
                			Difference between 1.0 (Maximum distance the robot should have from the obstacle) and the magnitude of rotation of the robot
                			(The more the robot has rotated, less speed to avoid collision with the obstacle)
                			And the addition of the robot's current distance from the obstacle to avoid the robot gets too far from the obstacle
                			(The more distance between the robot and the obstacle, greater speed addition)
                			Use of kp_rotation for tune the angular speed
                			'''
                			twist_msg.twist.linear.x = 0.0
                			twist_msg.twist.linear.y = 0.0
                			twist_msg.twist.linear.z = 0.0
                			twist_msg.twist.angular.x = 0.0
                			twist_msg.twist.angular.y = 0.0
                			# Obstacle still in front: turn away from it (clockwise)
                			if self.front_min < threshold:
                				twist_msg.twist.angular.z = -MAX_ANGULAR
                			# Obstacle beside the robot but not too close: turn back towards it to go round it
                			elif self.left_min > SIDE_GAP:
                				twist_msg.twist.angular.z = max(0.0, min(MAX_ANGULAR, kp_rotation*(1.0 - turn_magnitude + self.left_min)))
                			# Too close: turn away from it a little (clockwise)
                			else:
                				twist_msg.twist.angular.z = -0.5*MAX_ANGULAR		# Total angular speed of the robot
                			# Publish the velocity command
                			self.cmd_vel_pub.publish(twist_msg)
                			# Process callbacks to update position from odometry
                			rclpy.spin_once(self, timeout_sec=0.1)
                			
                # Eight line of the debug log for the current target coordinates of the robot
                #self.get_logger().info(f"8. Target X: {x_target}, Target Y: {y_target}, Target angle: {target_angle}")
                
                # Return to the original coordinates once the robot has avoided the obstacle
                x_target = x0
                y_target = y0
            
            # No LiDAR reading yet: wait for one
            else:
            	rclpy.spin_once(self, timeout_sec=0.1)
                    
                    

        # Stop when we've reached the target distance
        self.stop()

        # Print the final test results for the report
        elapsed = (self.get_clock().now() - start_time).nanoseconds / 1e9
        self.get_logger().info(
            f"FINAL TEST | Goal reached | Time: {elapsed:.1f} s | "
            f"Final position: ({self.x:.3f}, {self.y:.3f}) | "
            f"Error: {math.hypot(x0 - self.x, y0 - self.y):.3f} m | "
            f"Path length: {self.path_length:.2f} m | "
            f"Closest obstacle (LiDAR): {self.min_clearance:.3f} m")
    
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
