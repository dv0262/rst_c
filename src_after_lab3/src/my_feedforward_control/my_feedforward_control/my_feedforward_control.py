#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import TwistStamped
from rclpy.duration import Duration

class MyFeedforwardControl(Node):
    def __init__(self):
        super().__init__('my_feedforward_control')
        # Create a Publisher that sends TwistStamped type messages to the cmd_vel topic
        self.publisher = self.create_publisher(TwistStamped, 'cmd_vel', 10)
        
    def time_control(self, velocity, yawrate, time_seconds):
        """
        Control the robot at specified speed and time using feedforward control.

        This method implements time-based feedforward control. It publishes velocity
        commands continuously for a specified duration without checking the robot’s
        actual position or state. This is the essence of feedforward control - 
        executing predetermined commands based on time.

        Parameters:
            velocity: Forward/backward speed [m/s]
                - Positive: forward motion
                - Negative: backward motion
                - Zero: no linear motion
            yawrate: Rotation speed [rad/s]
                - Positive: counterclockwise rotation (left when moving forward)
                - Negative: clockwise rotation (right when moving forward)
                - Zero: no rotation
            time_seconds: Movement duration [seconds]
                - How long to maintain this velocity command
        """
        # Create a Twist message to hold the velocity command
        twist_msg = TwistStamped()
        twist_msg.header.stamp = self.get_clock().now().to_msg()
        twist_msg.header.frame_id = 'odom'
        twist_msg.twist.linear.x = velocity   # Set linear velocity (forward/backward)
        twist_msg.twist.linear.y = 0.0
        twist_msg.twist.linear.z = 0.0
        twist_msg.twist.angular.x = 0.0
        twist_msg.twist.angular.y = 0.0
        twist_msg.twist.angular.z = yawrate  # Set angular velocity (rotation)
        
        # Calculate the target end time
        # This is when we want to stop publishing this velocity command
        end_time = self.get_clock().now() + Duration(seconds=time_seconds)
        
        # Continue publishing velocity commands until the specified time
        # This loop ensures commands are sent regularly (every 0.1 seconds)
        # The robot needs continuous commands to maintain movement
        while self.get_clock().now() < end_time:
            # Publish the velocity command
            self.publisher.publish(twist_msg)
            # Process callbacks and wait 0.1 seconds
            # This prevents the loop from consuming too much CPU
            rclpy.spin_once(self, timeout_sec=0.1)

        # Note: Unlike the simple control example, this method doesn't explicitly stop
        # The next command in the sequence will determine the robot's next action
        
def main(args=None):
    rclpy.init(args=args)
    my_feedforward_control = MyFeedforwardControl()

    try:
        # Execute the following movement sequence
        my_feedforward_control.time_control(0.0, 0.0, 0.5)  # Stop
        my_feedforward_control.time_control(0.1, 0.0, 2.0)  # Forward
        my_feedforward_control.time_control(0.0, 0.0, 0.5)  # Stop
        my_feedforward_control.time_control(-0.1, 0.0, 2.0)  # Backward
        my_feedforward_control.time_control(0.0, 0.0, 0.5)  # Stop
        my_feedforward_control.time_control(0.0, 0.5, 2.0)  # Rotate left
        my_feedforward_control.time_control(0.0, 0.0, 0.5)  # Stop
        my_feedforward_control.time_control(0.0, -0.5, 2.0)  # Rotate right
        my_feedforward_control.time_control(0.0, 0.0, 0.5)  # Stop
    except KeyboardInterrupt:
        pass
    finally:
        my_feedforward_control.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
        
        
