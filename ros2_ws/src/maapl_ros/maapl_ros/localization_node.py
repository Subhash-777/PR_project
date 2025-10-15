#!/usr/bin/env python3
"""
ROS2 node for MAAPL localization
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped, PoseArray, Pose
import numpy as np

# Import MAAPL (adjust path as needed)
import sys
sys.path.append('/path/to/maapl')  # Update this path
from src.maapl import ParticleFilter, OdometryMotionModel, LikelihoodFieldModel


class MAAplLocalizationNode(Node):
    """ROS2 node for MAAPL particle filter localization"""
    
    def __init__(self):
        super().__init__('maapl_localization')
        
        # Parameters
        self.declare_parameter('num_particles', 500)
        self.declare_parameter('use_sinkhorn', True)
        
        num_particles = self.get_parameter('num_particles').value
        use_sinkhorn = self.get_parameter('use_sinkhorn').value
        
        # Initialize filter (map should be loaded separately)
        self.motion_model = OdometryMotionModel()
        # self.sensor_model = LikelihoodFieldModel(map_data)  # Load map
        
        self.pf = ParticleFilter(
            num_particles=num_particles,
            motion_model=self.motion_model,
            use_sinkhorn=use_sinkhorn
        )
        
        # Initialize particles (should be done after map is loaded)
        # init_pose = np.array([0, 0, 0])
        # init_cov = np.diag([1.0, 1.0, 0.3])**2
        # self.pf.initialize_particles(init_pose, init_cov)
        
        # Subscribers
        self.odom_sub = self.create_subscription(
            Odometry, '/odom', self.odom_callback, 10
        )
        self.scan_sub = self.create_subscription(
            LaserScan, '/scan', self.scan_callback, 10
        )
        
        # Publishers
        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, '/maapl_pose', 10
        )
        self.particle_pub = self.create_publisher(
            PoseArray, '/maapl_particles', 10
        )
        
        # State
        self.last_odom = None
        self.get_logger().info(f'MAAPL node initialized with {num_particles} particles')
    
    def odom_callback(self, msg):
        """Handle odometry messages"""
        if self.last_odom is not None:
            # Compute odometry delta
            dx = msg.pose.pose.position.x - self.last_odom.pose.pose.position.x
            dy = msg.pose.pose.position.y - self.last_odom.pose.pose.position.y
            
            # Extract yaw from quaternion (simplified)
            q = msg.pose.pose.orientation
            yaw = np.arctan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y**2 + q.z**2))
            
            q_last = self.last_odom.pose.pose.orientation
            yaw_last = np.arctan2(2*(q_last.w*q_last.z + q_last.x*q_last.y),
                                 1 - 2*(q_last.y**2 + q_last.z**2))
            
            dtheta = yaw - yaw_last
            
            # Predict
            odometry = np.array([dx, dy, dtheta])
            self.pf.predict(odometry)
        
        self.last_odom = msg
    
    def scan_callback(self, msg):
        """Handle laser scan messages"""
        # Convert scan to numpy
        ranges = np.array(msg.ranges)
        angles = np.linspace(msg.angle_min, msg.angle_max, len(ranges))
        
        # Update filter
        if hasattr(self.pf, 'sensor_model') and self.pf.sensor_model is not None:
            self.pf.update(ranges, angles)
            self.pf.resample()
        
        # Publish estimate
        self.publish_pose()
        self.publish_particles()
    
    def publish_pose(self):
        """Publish estimated pose"""
        est_pose, cov = self.pf.get_estimate()
        
        msg = PoseWithCovarianceStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        
        msg.pose.pose.position.x = est_pose[0]
        msg.pose.pose.position.y = est_pose[1]
        msg.pose.pose.position.z = 0.0
        
        # Convert yaw to quaternion
        yaw = est_pose[2]
        msg.pose.pose.orientation.z = np.sin(yaw/2)
        msg.pose.pose.orientation.w = np.cos(yaw/2)
        
        # Set covariance
        for i in range(3):
            for j in range(3):
                msg.pose.covariance[i*6 + j] = cov[i, j]
        
        self.pose_pub.publish(msg)
    
    def publish_particles(self):
        """Publish particle cloud for visualization"""
        msg = PoseArray()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        
        for particle in self.pf.particles:
            pose = Pose()
            pose.position.x = particle[0]
            pose.position.y = particle[1]
            pose.position.z = 0.0
            
            yaw = particle[2]
            pose.orientation.z = np.sin(yaw/2)
            pose.orientation.w = np.cos(yaw/2)
            
            msg.poses.append(pose)
        
        self.particle_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = MAAplLocalizationNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
