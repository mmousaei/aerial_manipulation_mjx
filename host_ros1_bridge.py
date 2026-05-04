#!/usr/bin/env python3

import rospy
import socket
import json
import threading
import time
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped, WrenchStamped
from mppi_cuda_node.msg import Target  # Custom message: Header header, geometry_msgs/Pose pose, geometry_msgs/Wrench ee_force
from std_msgs.msg import Bool
import numpy as np
from tf.transformations import quaternion_matrix, euler_from_quaternion

class HostROS1Bridge:
    def __init__(self):
        rospy.init_node('host_ros1_bridge', anonymous=True)
        
        # Create UDP socket to send to Docker container
        self.udp_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.docker_ip = 'localhost'  # Use localhost since Docker is on same host
        self.docker_port = 9091
        
        # Latest EE force (body frame) from sensor
        self.latest_ee_force_body = np.zeros(3)

        # Whether incoming odometry twist is in body frame and needs rotation to world
        self.twist_is_body = rospy.get_param("~twist_is_body", False)

        # ROS 1 subscribers
        rospy.Subscriber('/odometry', Odometry, self.odometry_callback)
        rospy.Subscriber('/mppi/activate', Bool, self.activate_callback)
        rospy.Subscriber('/mppi/target', Target, self.combined_target_callback)
        rospy.Subscriber('/ft_data_filtered', WrenchStamped, self.ee_force_sensor_callback)
        
        # ROS 1 publishers (for MPPI output from Docker)
        self.mpc_target_pub = rospy.Publisher('/mpc/target', PoseStamped, queue_size=10)
        self.mppi_debug_pub = rospy.Publisher('/mppi_debug/target', PoseStamped, queue_size=10)
        self.mpc_ee_force_target_pub = rospy.Publisher('/mpc/ee_force_target', WrenchStamped, queue_size=10)
        
        # Start UDP listener for messages from Docker
        self.udp_listener = threading.Thread(target=self.udp_listener)
        self.udp_listener.daemon = True
        self.udp_listener.start()
        
        rospy.loginfo("Host ROS 1 Bridge initialized")
        rospy.loginfo(f"Sending to Docker at {self.docker_ip}:{self.docker_port}")
        rospy.loginfo("Subscribing to: /odometry, /mppi/activate, /mppi/target, /ft_data_filtered")
        rospy.loginfo("Publishing to: /mpc/target, /mppi_debug/target, /mpc/ee_force_target")
        
    def odometry_callback(self, msg):
        """Forward odometry to Docker container"""
        try:
            # Transform linear velocity only if twist is provided in body frame
            q = msg.pose.pose.orientation
            R = quaternion_matrix([q.x, q.y, q.z, q.w])[:3, :3]
            if self.twist_is_body:
                v_body = np.array([
                    msg.twist.twist.linear.x,
                    msg.twist.twist.linear.y,
                    msg.twist.twist.linear.z,
                ])
                v_world = (R @ v_body).tolist()
            else:
                v_world = [
                    msg.twist.twist.linear.x,
                    msg.twist.twist.linear.y,
                    msg.twist.twist.linear.z,
                ]

            # Transform latest EE force from body to world frame
            f_body = self.latest_ee_force_body
            f_world = (R @ f_body).tolist()

            odom_data = {
                'type': 'odometry',
                'data': {
                    'timestamp': {
                        'sec': msg.header.stamp.secs,
                        'nsec': msg.header.stamp.nsecs
                    },
                    'position': {
                        'x': msg.pose.pose.position.x,
                        'y': msg.pose.pose.position.y,
                        'z': msg.pose.pose.position.z
                    },
                    'velocity': {
                        'x': v_world[0],
                        'y': v_world[1],
                        'z': v_world[2]
                    },
                    'orientation': {
                        'w': msg.pose.pose.orientation.w,
                        'x': msg.pose.pose.orientation.x,
                        'y': msg.pose.pose.orientation.y,
                        'z': msg.pose.pose.orientation.z
                    },
                    'angular_velocity': {
                        'x': msg.twist.twist.angular.x,
                        'y': msg.twist.twist.angular.y,
                        'z': msg.twist.twist.angular.z
                    },
                    'ee_force': {
                        'x': f_world[0],
                        'y': f_world[1],
                        'z': f_world[2]
                    }
                }
            }
            
            self.udp_socket.sendto(json.dumps(odom_data).encode(), (self.docker_ip, self.docker_port))
            rospy.loginfo(f"Forwarded odometry to Docker: pos=[{msg.pose.pose.position.x:.2f}, {msg.pose.pose.position.y:.2f}, {msg.pose.pose.position.z:.2f}]")
        except Exception as e:
            rospy.logerr(f"Error forwarding odometry: {e}")
    
    def activate_callback(self, msg):
        """Forward activation message to Docker container"""
        try:
            activate_data = {
                'type': 'activate',
                'data': {
                    'data': msg.data
                }
            }
            
            self.udp_socket.sendto(json.dumps(activate_data).encode(), (self.docker_ip, self.docker_port))
            rospy.loginfo(f"Forwarded activation to Docker: {msg.data}")
        except Exception as e:
            rospy.logerr(f"Error forwarding activation: {e}")
    
    def combined_target_callback(self, msg):
        """Forward combined target (pose + EE force) from custom message to Docker container.

        Expected custom message type: mppi_msgs/Target with fields:
          - std_msgs/Header header
          - geometry_msgs/Pose pose
          - geometry_msgs/Wrench ee_force
        """
        try:
            # Forward pose/orientation as existing 'target' payload
            target_data = {
                'type': 'target',
                'data': {
                    'position': {
                        'x': msg.pose.position.x,
                        'y': msg.pose.position.y,
                        'z': msg.pose.position.z
                    },
                    'orientation': {
                        'w': msg.pose.orientation.w,
                        'x': msg.pose.orientation.x,
                        'y': msg.pose.orientation.y,
                        'z': msg.pose.orientation.z
                    }
                }
            }
            self.udp_socket.sendto(json.dumps(target_data).encode(), (self.docker_ip, self.docker_port))
            rospy.loginfo(f"Forwarded target to Docker: pos=[{msg.pose.position.x:.2f}, {msg.pose.position.y:.2f}, {msg.pose.position.z:.2f}]")

            # Forward EE force as existing 'ee_force_target' payload for backward compatibility
            ee_data = {
                'type': 'ee_force_target',
                'data': {
                    'force': {
                        'x': msg.ee_force.force.x,
                        'y': msg.ee_force.force.y,
                        'z': msg.ee_force.force.z
                    }
                }
            }
            self.udp_socket.sendto(json.dumps(ee_data).encode(), (self.docker_ip, self.docker_port))
            rospy.loginfo(f"Forwarded EE force target to Docker: f=({msg.ee_force.force.x:.2f},{msg.ee_force.force.y:.2f},{msg.ee_force.force.z:.2f})")
        except Exception as e:
            rospy.logerr(f"Error forwarding combined target: {e}")

    def ee_force_sensor_callback(self, msg):
        """Update latest measured EE force from /ft_data_filtered (assumed body frame)."""
        try:
            self.latest_ee_force_body = np.array([
                msg.wrench.force.x,
                msg.wrench.force.y,
                msg.wrench.force.z,
            ])
        except Exception as e:
            rospy.logerr(f"Error reading /ft_data_filtered: {e}")
    
    def udp_listener(self):
        """Listen for messages from Docker container"""
        # Create UDP socket to receive from Docker
        recv_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        recv_socket.bind(('0.0.0.0', 9092))  # Listen on port 9092
        
        rospy.loginfo("UDP listener started on port 9092")
        
        while not rospy.is_shutdown():
            try:
                data, addr = recv_socket.recvfrom(4096)
                message = json.loads(data.decode())
                
                if message.get('type') == 'mpc_target':
                    self.handle_mpc_target(message['data'])
                elif message.get('type') == 'mpc_ee_force_target':
                    self.handle_mpc_ee_force_target(message['data'])
                    
            except socket.error:
                time.sleep(0.01)
            except Exception as e:
                rospy.logerr(f"Error processing UDP message: {e}")
                time.sleep(0.01)
    
    def handle_mpc_target(self, data):
        """Handle MPC target message from Docker"""
        try:
            # Create ROS 1 PoseStamped messages
            msg_quat = PoseStamped()
            msg_quat.header.stamp = rospy.Time.now()
            msg_quat.header.frame_id = "world"

            # Set position (same for both messages)
            msg_quat.pose.position.x = data['position']['x']
            msg_quat.pose.position.y = data['position']['y']
            msg_quat.pose.position.z = data['position']['z']

            # Set quaternion orientation for debug topic
            msg_quat.pose.orientation.w = data['orientation']['w']
            msg_quat.pose.orientation.x = data['orientation']['x']
            msg_quat.pose.orientation.y = data['orientation']['y']
            msg_quat.pose.orientation.z = data['orientation']['z']

            # Build Euler orientation for /mpc/target: x=roll, y=pitch, z=yaw (w ignored)
            qx = data['orientation']['x']
            qy = data['orientation']['y']
            qz = data['orientation']['z']
            qw = data['orientation']['w']
            roll, pitch, yaw = euler_from_quaternion([qx, qy, qz, qw])

            msg_euler = PoseStamped()
            msg_euler.header.stamp = msg_quat.header.stamp
            msg_euler.header.frame_id = msg_quat.header.frame_id
            msg_euler.pose.position.x = msg_quat.pose.position.x
            msg_euler.pose.position.y = msg_quat.pose.position.y
            msg_euler.pose.position.z = msg_quat.pose.position.z
            msg_euler.pose.orientation.x = roll
            msg_euler.pose.orientation.y = pitch
            msg_euler.pose.orientation.z = yaw
            # orientation.w intentionally left at default (ignored)

            # Publish to ROS 1 topics
            self.mpc_target_pub.publish(msg_euler)
            self.mppi_debug_pub.publish(msg_quat)

            rospy.loginfo(
                f"Published MPC target (Euler) from Docker: pos=[{msg_euler.pose.position.x:.2f}, {msg_euler.pose.position.y:.2f}, {msg_euler.pose.position.z:.2f}], rpy=({roll:.2f},{pitch:.2f},{yaw:.2f})"
            )
        except Exception as e:
            rospy.logerr(f"Error handling MPC target: {e}")

    def handle_mpc_ee_force_target(self, data):
        """Handle MPC EE force target message from Docker"""
        try:
            msg = WrenchStamped()
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = "world"
            msg.wrench.force.x = data['force']['x']
            msg.wrench.force.y = data['force']['y']
            msg.wrench.force.z = data['force']['z']
            # Torques unused
            self.mpc_ee_force_target_pub.publish(msg)
            rospy.loginfo(f"Published MPC EE force target from Docker: f=({msg.wrench.force.x:.2f},{msg.wrench.force.y:.2f},{msg.wrench.force.z:.2f})")
        except Exception as e:
            rospy.logerr(f"Error handling MPC EE force target: {e}")

def main():
    try:
        bridge = HostROS1Bridge()
        rospy.spin()
    except KeyboardInterrupt:
        rospy.loginfo("Shutting down Host ROS 1 Bridge")
    except Exception as e:
        rospy.logerr(f"Error in main: {e}")

if __name__ == '__main__':
    main()
