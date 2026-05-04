#!/usr/bin/env python3
"""
Python implementation of sweep_analysis.m for building a lookup table of wrenchspace
(omnidirectional sphere inscribed inside the wrenchspace) for a fully actuated hexarotor.

This script performs a sweep across roll/pitch angles and wind forces to compute
the maximum inscribed sphere radius in the acceleration manipulability space.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from scipy.optimize import linprog
import itertools
import pickle
import os
from typing import Tuple, List, Dict, Optional
import time


class Rotor:
    """Represents a single rotor with its configuration and properties, matching MATLAB rotor.m."""

    def __init__(self, arm_angle: float, rotation_direction: int,
                 arm_length: float = 0.4, dihedral_angle: float = 0.0,
                 sideward_angle: float = 0.0, inward_angle: float = 0.0,
                 lower_speed_percentage: float = 15.0, upper_speed_percentage: float = 100.0):
        """
        Initialize a rotor.

        Args:
            arm_angle: Placement angle in degrees (0-360)
            rotation_direction: -1 for CW, +1 for CCW around Z (Z downward)
            arm_length: Length of the arm in meters
            dihedral_angle: Dihedral angle in degrees
            sideward_angle: Sideward tilt angle in degrees
            inward_angle: Inward tilt angle in degrees
        """
        # Geometry (degrees)
        self.arm_angle_deg = arm_angle
        self.rotation_direction = rotation_direction
        self.arm_length = arm_length
        self.dihedral_angle_deg = dihedral_angle
        self.sideward_angle_deg = sideward_angle
        self.inward_angle_deg = inward_angle

        # Motor/prop constants (match simulator/rotor.m)
        self.Kv = 475.0  # RPM/V
        self.BatteryVoltage = 22.2  # V
        self.ThrustConstant = 1.08105e-4 / 5.0
        self.TorqueConstant = self.ThrustConstant * 0.05

        # Speed limits (percentages)
        self.UpperSpeedPercentage = upper_speed_percentage
        self.LowerSpeedPercentage = lower_speed_percentage

        # Derived
        self.R_BR = np.eye(3)
        self.position = np.zeros(3)
        self.RPMLimit = 0.0
        self.max_speed = 0.0  # rad/s
        self.min_speed = 0.0  # rad/s

        self._update_structure()

    def _rot_x_deg(self, angle_deg: float) -> np.ndarray:
        a = np.deg2rad(angle_deg)
        c, s = np.cos(a), np.sin(a)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])

    def _rot_y_deg(self, angle_deg: float) -> np.ndarray:
        a = np.deg2rad(angle_deg)
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])

    def _rot_z_deg(self, angle_deg: float) -> np.ndarray:
        a = np.deg2rad(angle_deg)
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def _update_structure(self):
        # Orientation: rotorZB * rotorXp * rotorYpp (deg), as in MATLAB
        rotorZB = self._rot_z_deg(self.arm_angle_deg + 90.0)
        rotorXp = self._rot_x_deg(self.inward_angle_deg)
        rotorYpp = self._rot_y_deg(self.sideward_angle_deg)
        self.R_BR = rotorZB @ rotorXp @ rotorYpp

        # Position in body frame (deg inputs)
        di = np.deg2rad(self.dihedral_angle_deg)
        aa = np.deg2rad(self.arm_angle_deg)
        rx = self.arm_length * np.cos(di) * np.cos(aa)
        ry = self.arm_length * np.cos(di) * np.sin(aa)
        rz = -self.arm_length * np.sin(di)
        self.position = np.array([rx, ry, rz])

        # Speed limits
        self.RPMLimit = self.Kv * self.BatteryVoltage
        # Convert RPM to rad/s: RPM/60*2π = RPM/30*π
        self.max_speed = (self.UpperSpeedPercentage / 100.0) * (self.RPMLimit / 30.0 * np.pi)
        self.min_speed = (self.LowerSpeedPercentage / 100.0) * (self.RPMLimit / 30.0 * np.pi)

    def get_thrust_force_per_unit_input(self) -> np.ndarray:
        # Body-frame thrust per unit ω^2 input
        return self.R_BR @ np.array([0.0, 0.0, -self.ThrustConstant])

    def get_reaction_moment_per_unit_input(self) -> np.ndarray:
        # Body-frame reaction moment per unit ω^2 input
        return self.R_BR @ np.array([0.0, 0.0, self.rotation_direction * self.TorqueConstant])

    def get_thrust_moment_per_unit_input(self) -> np.ndarray:
        # r x F per unit ω^2 input
        F = self.get_thrust_force_per_unit_input()
        return np.cross(self.position, F)


class TiltedHex:
    """Fully actuated tilted hexarotor configuration."""
    
    def __init__(self):
        """Initialize the tilted hexarotor configuration."""
        # Rotor configuration (from tilted_hex.m)
        rotor_placement_angles = [30, 90, 150, 210, 270, 330]  # degrees
        rotor_rotation_directions = [-1, 1, -1, 1, -1, 1]
        rotor_sideward_angles = [-30, 30, -30, 30, -30, 30]  # degrees
        
        # Create rotors
        self.rotors = []
        for i in range(6):
            rotor = Rotor(
                arm_angle=rotor_placement_angles[i],
                rotation_direction=rotor_rotation_directions[i],
                sideward_angle=rotor_sideward_angles[i]
            )
            self.rotors.append(rotor)
        
        # Vehicle properties
        self.total_mass = 2.0  # kg
        self.gravity = np.array([0, 0, 9.80665])  # m/s^2
        
        # State
        self.position = np.zeros(3)
        self.velocity = np.zeros(3)
        self.rpy = np.zeros(3)  # roll, pitch, yaw in degrees
        self.omega = np.zeros(3)
        
        # Calculate dynamics matrices
        self._calculate_dynamics_matrices()
        
    def _calculate_dynamics_matrices(self):
        """Calculate NE_L and NE_M matrices for Newton-Euler dynamics."""
        n_rotors = len(self.rotors)
        
        # L matrix (thrust forces)
        self.NE_L = np.zeros((3, n_rotors))
        for i, rotor in enumerate(self.rotors):
            self.NE_L[:, i] = rotor.get_thrust_force_per_unit_input()
        
        # G matrix (reaction moments)
        NE_G = np.zeros((3, n_rotors))
        for i, rotor in enumerate(self.rotors):
            NE_G[:, i] = rotor.get_reaction_moment_per_unit_input()
        
        # F matrix (thrust moments)
        NE_F = np.zeros((3, n_rotors))
        for i, rotor in enumerate(self.rotors):
            NE_F[:, i] = rotor.get_thrust_moment_per_unit_input()
        
        # M matrix (total moments)
        self.NE_M = NE_F + NE_G
        
    def set_initial_state(self, position: np.ndarray, velocity: np.ndarray, 
                         rpy: np.ndarray, omega: np.ndarray):
        """Set the initial state of the vehicle."""
        self.position = position.copy()
        self.velocity = velocity.copy()
        self.rpy = rpy.copy()
        self.omega = omega.copy()
        
    def get_rotation_matrix(self) -> np.ndarray:
        """Get rotation matrix from body to inertial frame."""
        roll, pitch, yaw = np.deg2rad(self.rpy)
        
        # Rotation matrices
        R_x = self._rotation_matrix_x(roll)
        R_y = self._rotation_matrix_y(pitch)
        R_z = self._rotation_matrix_z(yaw)
        
        # Combined rotation matrix (ZYX order)
        return R_z @ R_y @ R_x
    
    def _rotation_matrix_x(self, angle: float) -> np.ndarray:
        """Rotation matrix around x-axis."""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    
    def _rotation_matrix_y(self, angle: float) -> np.ndarray:
        """Rotation matrix around y-axis."""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    
    def _rotation_matrix_z(self, angle: float) -> np.ndarray:
        """Rotation matrix around z-axis."""
        c, s = np.cos(angle), np.sin(angle)
        return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    
    def calculate_acceleration_manipulability(self, wind_force: np.ndarray, 
                                            rotor_speeds: np.ndarray) -> np.ndarray:
        """
        Calculate acceleration manipulability for given rotor speeds.
        
        Args:
            wind_force: External wind force in inertial frame (N)
            rotor_speeds: Rotor speeds (percentage)
            
        Returns:
            Acceleration in inertial frame (m/s^2)
        """
        # Convert rotor speeds to squared values (assuming quadratic relationship)
        rotor_speeds_squared = np.abs(rotor_speeds) * rotor_speeds
        
        # Get rotation matrix
        R_BI = self.get_rotation_matrix().T  # Body to inertial
        
        # Calculate acceleration
        F = (R_BI @ self.NE_L) / self.total_mass
        accel = self.gravity + wind_force / self.total_mass + F @ rotor_speeds_squared
        
        return accel


class WrenchspaceAnalyzer:
    """Analyzes the wrenchspace and computes maximum inscribed sphere."""
    
    def __init__(self, vehicle: TiltedHex, n_steps: int = 3):
        """
        Initialize the analyzer.
        
        Args:
            vehicle: The vehicle to analyze
            n_steps: Number of steps for discretizing rotor speeds
        """
        self.vehicle = vehicle
        self.n_steps = n_steps
        
    def analyze_linear_accelerations(self, wind_force: np.ndarray) -> np.ndarray:
        """
        Analyze all possible linear accelerations for given wind force.
        
        Args:
            wind_force: External wind force
            
        Returns:
            Array of achievable accelerations
        """
        n_rotors = len(self.vehicle.rotors)
        n_total = self.n_steps ** n_rotors
        
        # Get rotor speed limits
        min_speeds = np.array([rotor.min_speed for rotor in self.vehicle.rotors])
        max_speeds = np.array([rotor.max_speed for rotor in self.vehicle.rotors])
        
        # Calculate step sizes
        steps = (max_speeds - min_speeds) / (self.n_steps - 1)
        
        accelerations = np.zeros((n_total, 3))
        
        # Generate all combinations of rotor speeds
        for i in range(n_total):
            # Convert index to rotor speeds
            rotor_speeds = self._index_to_rotor_speeds(i, min_speeds, steps)
            
            # Calculate acceleration
            accelerations[i] = self.vehicle.calculate_acceleration_manipulability(
                wind_force, rotor_speeds
            )
        
        return accelerations
    
    def _index_to_rotor_speeds(self, index: int, min_speeds: np.ndarray, 
                              steps: np.ndarray) -> np.ndarray:
        """Convert index to rotor speeds using base-n_steps representation."""
        n_rotors = len(min_speeds)
        rotor_speeds = np.zeros(n_rotors)
        
        # Convert index to base-n_steps representation (reverse order)
        for i in range(n_rotors):
            rotor_speeds[n_rotors - 1 - i] = min_speeds[n_rotors - 1 - i] + (index % self.n_steps) * steps[n_rotors - 1 - i]
            index //= self.n_steps
        
        return rotor_speeds
    
    def get_maximum_inscribed_sphere(self, accelerations: np.ndarray, 
                                   center: np.ndarray = None) -> Tuple[float, np.ndarray]:
        """
        Calculate the maximum inscribed sphere in the acceleration space.
        
        Args:
            accelerations: Array of achievable accelerations
            center: Center point for the sphere (default: origin)
            
        Returns:
            Tuple of (radius, contact_point)
        """
        if center is None:
            # Center around gravity (no wind here since accelerations already include wind/mass)
            center = self.vehicle.gravity
        
        # Check if we have enough points for 3D convex hull
        if len(accelerations) < 4:
            return 0.0, np.zeros(3)
        
        # Check rank of acceleration matrix (must be full 3D)
        rank = np.linalg.matrix_rank(accelerations, tol=1e-4)
        if rank < 3:
            return 0.0, np.zeros(3)
        
        try:
            # Build convex hull
            hull = ConvexHull(accelerations, qhull_options='QJ')
            
            # Check if center is inside convex hull
            if not self._point_in_convex_hull(center, accelerations):
                return 0.0, np.zeros(3)
            
            # Find true closest distance to each triangle on the hull
            min_distance = float('inf')
            contact_point = np.zeros(3)
            for tri in hull.simplices:
                a, b, c = accelerations[tri[0]], accelerations[tri[1]], accelerations[tri[2]]
                cp = self._closest_point_on_triangle(center, a, b, c)
                d = np.linalg.norm(cp - center)
                if d < min_distance:
                    min_distance = d
                    contact_point = cp
            return float(min_distance), contact_point
            
        except Exception:
            return 0.0, np.zeros(3)
    
    def _point_in_convex_hull(self, point: np.ndarray, points: np.ndarray) -> bool:
        """Check if a point is inside the convex hull using Delaunay."""
        try:
            from scipy.spatial import Delaunay
            tri = Delaunay(points, qhull_options='QJ')
            return tri.find_simplex(point) >= 0
        except Exception:
            return False
    
    def _point_to_plane_distance(self, point: np.ndarray, 
                                plane_points: np.ndarray) -> Tuple[float, np.ndarray]:
        """Calculate distance from point to plane defined by three points."""
        # Get two vectors in the plane
        v1 = plane_points[1] - plane_points[0]
        v2 = plane_points[2] - plane_points[0]
        
        # Calculate normal vector
        normal = np.cross(v1, v2)
        normal = normal / np.linalg.norm(normal)
        
        # Calculate distance from point to plane
        distance = np.abs(np.dot(point - plane_points[0], normal))
        
        # Find closest point on plane
        closest_point = point - distance * normal
        
        return distance, closest_point

    def _closest_point_on_triangle(self, p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
        """Closest point on triangle ABC to point P (Christer Ericson, Real-Time Collision Detection)."""
        ab = b - a
        ac = c - a
        ap = p - a
        d1 = np.dot(ab, ap)
        d2 = np.dot(ac, ap)
        if d1 <= 0.0 and d2 <= 0.0:
            return a
        bp = p - b
        d3 = np.dot(ab, bp)
        d4 = np.dot(ac, bp)
        if d3 >= 0.0 and d4 <= d3:
            return b
        vc = d1 * d4 - d3 * d2
        if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
            v = d1 / (d1 - d3)
            return a + v * ab
        cp = p - c
        d5 = np.dot(ab, cp)
        d6 = np.dot(ac, cp)
        if d6 >= 0.0 and d5 <= d6:
            return c
        vb = d5 * d2 - d1 * d6
        if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
            w = d2 / (d2 - d6)
            return a + w * ac
        va = d3 * d6 - d5 * d4
        if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
            w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
            return b + w * (c - b)
        denom = 1.0 / (va + vb + vc)
        v = vb * denom
        w = vc * denom
        return a + ab * v + ac * w
    
    def analyze_omni(self, wind_force: np.ndarray) -> float:
        """
        Analyze omnidirectional acceleration capability.
        
        Args:
            wind_force: External wind force
            
        Returns:
            Maximum inscribed sphere radius
        """
        accelerations = self.analyze_linear_accelerations(wind_force)
        radius, _ = self.get_maximum_inscribed_sphere(accelerations)
        return radius


def build_w_matrix(vehicle: TiltedHex, use_6d: bool = False) -> np.ndarray:
    """Build the body-frame wrench mapping matrix W such that w = W * omega^2.

    Align sign with controller's wrench convention (positive Fz lifts upward):
    Rotor thrust on the body in NE_L points along body -Z by construction; we flip
    sign so that positive commanded Fz corresponds to lift (upward in body frame).
    """
    if use_6d:
        W = np.vstack([-vehicle.NE_L, -vehicle.NE_M])
    else:
        W = -vehicle.NE_L
    return W.astype(np.float32)


def actuator_box_vertices_omega2(vehicle: TiltedHex) -> np.ndarray:
    """Enumerate all 2^N corners of the actuator box in omega^2 coordinates.

    Note: include zero as the lower bound to ensure the origin is inside the polytope
    (required for star-clip feasibility in the controller).
    """
    mins = np.array([r.min_speed for r in vehicle.rotors], dtype=np.float64)
    maxs = np.array([r.max_speed for r in vehicle.rotors], dtype=np.float64)
    # Force lower bound to zero to include origin
    mins2 = np.zeros_like(mins)
    maxs2 = maxs * maxs
    corners: List[np.ndarray] = []
    for bits in itertools.product([0, 1], repeat=len(vehicle.rotors)):
        x = np.where(np.array(bits, dtype=np.int32) == 0, mins2, maxs2)
        corners.append(x)
    return np.stack(corners, axis=0).astype(np.float32)


def hrep_from_vertices(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute H-representation (A, b) s.t. A x <= b for the convex hull of points."""
    if points.shape[0] < points.shape[1] + 1:
        # Not enough points to define a full-dimensional hull
        return np.zeros((0, points.shape[1]), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    hull = ConvexHull(points, qhull_options='QJ')
    eq = hull.equations  # shape [H, d+1], each row: n^T x + d = 0, with interior satisfying n^T x + d <= 0
    A = eq[:, :-1].copy()
    b = (-eq[:, -1]).copy()
    return A.astype(np.float32), b.astype(np.float32)


def chebyshev_ball(A: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Compute Chebyshev center and radius for polytope {x | A x <= b}.

    Returns (c, r, A_unit, b_unit) where rows are unit-normalized for geometric radius.
    """
    if A.size == 0:
        d = 3
        return np.zeros((d,), dtype=np.float32), 0.0, A.astype(np.float32), b.astype(np.float32)
    norms = np.linalg.norm(A, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    A_unit = A / norms
    b_unit = b / norms[:, 0]
    d = A.shape[1]
    c_vec = np.zeros(d + 1, dtype=np.float64)
    c_vec[-1] = -1.0  # maximize r by minimizing -r
    A_ub = np.hstack([A_unit.astype(np.float64), np.ones((A_unit.shape[0], 1), dtype=np.float64)])
    b_ub = b_unit.astype(np.float64)
    bounds = [(None, None)] * d + [(0.0, None)]
    res = linprog(c_vec, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')
    if not res.success:
        return np.zeros((d,), dtype=np.float32), 0.0, A_unit.astype(np.float32), b_unit.astype(np.float32)
    c = res.x[:d].astype(np.float32)
    r = float(res.x[-1])
    return c, r, A_unit.astype(np.float32), b_unit.astype(np.float32)


def export_wrenchspace(vehicle: TiltedHex, use_6d: bool, out_path: str) -> None:
    """Export H-rep and Chebyshev ball of the body-frame wrenchspace to NPZ."""
    W = build_w_matrix(vehicle, use_6d=use_6d)  # [D, N]
    omega2_vertices = actuator_box_vertices_omega2(vehicle)  # [2^N, N]
    pts = omega2_vertices @ W.T  # [2^N, D]
    A, b = hrep_from_vertices(pts)
    c, r, A_unit, b_unit = chebyshev_ball(A, b)
    os.makedirs(os.path.dirname(out_path), exist_ok=True) if os.path.dirname(out_path) else None
    np.savez(out_path,
             A_body=A,
             b_body=b,
             A_unit=A_unit,
             b_unit=b_unit,
             cheb_center=c,
             cheb_radius=np.array([r], dtype=np.float32),
             W=W.astype(np.float32))


def main():
    """Main function to perform the sweep analysis."""
    print("Starting sweep analysis for tilted hexarotor...")
    
    # Create vehicle
    vehicle = TiltedHex()
    analyzer = WrenchspaceAnalyzer(vehicle, n_steps=3)
    
    # Test mode - use smaller ranges for initial testing
    test_mode = False
    
    if test_mode:
        print("Running in TEST MODE with reduced ranges...")
        # Define sweep parameters (test mode)
        rp_step = 10.0  # degrees
        rp_start = -10.0
        rp_end = 10.0
        
        wind_step = 2.0  # newtons
        wind_start = -2.0
        wind_end = 2.0
    else:
        # Define sweep parameters (full mode)
        rp_step = 1.0  # degrees
        rp_start = -20.0
        rp_end = 20.0
        
        wind_step = 2.0  # newtons
        wind_start = -2.0
        wind_end = 2.0
    
    # Calculate dimensions
    rp_range = np.arange(rp_start, rp_end + rp_step, rp_step)
    wind_range = np.arange(wind_start, wind_end + wind_step, wind_step)
    
    rp_size = len(rp_range)
    wind_size = len(wind_range)
    
    print(f"Roll/Pitch range: {rp_start} to {rp_end} degrees (step: {rp_step})")
    print(f"Wind range: {wind_start} to {wind_end} N (step: {wind_step})")
    print(f"Total combinations: {rp_size} x {rp_size} x {wind_size} x {wind_size} x {wind_size}")
    
    # Initialize result arrays
    omni_radius_5d = np.zeros((rp_size, rp_size, wind_size, wind_size, wind_size))
    omni_radius_2d = np.zeros((rp_size, rp_size))
    
    # Set initial state
    position = np.zeros(3)
    velocity = np.zeros(3)
    omega = np.zeros(3)
    
    total_combinations = rp_size * rp_size * wind_size * wind_size * wind_size
    current_combination = 0
    start_time = time.time()
    
    # Perform sweep
    for i, roll in enumerate(rp_range):
        for j, pitch in enumerate(rp_range):
            # Set vehicle state
            rpy = np.array([roll, pitch, 0.0])
            vehicle.set_initial_state(position, velocity, rpy, omega)
            
            for l, x in enumerate(wind_range):
                for m, y in enumerate(wind_range):
                    for n, z in enumerate(wind_range):
                        # Define wind force
                        wind_force = np.array([x, y, z])
                        
                        # Analyze omnidirectional capability
                        radius = analyzer.analyze_omni(wind_force)
                        omni_radius_5d[i, j, l, m, n] = radius
                        
                        # Update progress
                        current_combination += 1
                        progress = (current_combination / total_combinations) * 100
                        
                        if current_combination % 1000 == 0 or current_combination == total_combinations:
                            elapsed_time = time.time() - start_time
                            estimated_total = elapsed_time * total_combinations / current_combination
                            remaining_time = estimated_total - elapsed_time
                            
                            print(f"[roll={roll:.1f}, pitch={pitch:.1f}, x={x:.1f}, y={y:.1f}, z={z:.1f}]")
                            print(f"Radius: {radius:.4f}")
                            print(f"Progress: {progress:.2f}% ({current_combination}/{total_combinations})")
                            print(f"Elapsed: {elapsed_time:.1f}s, Remaining: {remaining_time:.1f}s")
                            print("-" * 50)
            
            # Calculate 2D result (no wind)
            wind_force_zero = np.zeros(3)
            radius_2d = analyzer.analyze_omni(wind_force_zero)
            omni_radius_2d[i, j] = radius_2d
    
    # Save results
    print("Saving results...")
    
    # Save 5D results
    np.save('omni_radius_5d_rp_f-ext_swept.npy', omni_radius_5d)
    
    # Save 2D results
    np.save('omni_radius_2d_rp_swept.npy', omni_radius_2d)
    
    # Save metadata
    metadata = {
        'rp_step': rp_step,
        'rp_start': rp_start,
        'rp_end': rp_end,
        'wind_step': wind_step,
        'wind_start': wind_start,
        'wind_end': wind_end,
        'rp_size': rp_size,
        'wind_size': wind_size,
        'total_time': time.time() - start_time
    }
    
    with open('sweep_metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    
    print(f"Analysis completed in {time.time() - start_time:.1f} seconds")
    print("Results saved to:")
    print("- omni_radius_5d_rp_f-ext_swept.npy")
    print("- omni_radius_2d_rp_swept.npy")
    print("- sweep_metadata.pkl")

    # Export body-frame force-only wrenchspace H-rep and Chebyshev ball for MPPI
    try:
        out_npz_force = os.path.join('data', 'wrenchspace_body_force3d.npz')
        export_wrenchspace(vehicle, use_6d=False, out_path=out_npz_force)
        print(f"Exported wrenchspace artifact: {out_npz_force}")
    except Exception as e:
        print(f"Warning: failed to export wrenchspace NPZ (force-only): {e}")
    
    # Create visualization
    create_visualization(omni_radius_2d, rp_range, metadata)


def create_visualization(omni_radius_2d: np.ndarray, rp_range: np.ndarray, 
                        metadata: Dict):
    """Create visualization of the results."""
    print("Creating visualization...")
    
    # Create 2D heatmap
    plt.figure(figsize=(10, 8))
    plt.imshow(omni_radius_2d, extent=[rp_range[0], rp_range[-1], 
                                       rp_range[0], rp_range[-1]], 
               origin='lower', cmap='viridis')
    plt.colorbar(label='Omnidirectional Radius (m/s²)')
    plt.xlabel('Roll Angle (degrees)')
    plt.ylabel('Pitch Angle (degrees)')
    plt.title('Omnidirectional Acceleration Capability\n(No Wind Force)')
    plt.grid(True, alpha=0.3)
    
    # Add contour lines
    contour_levels = np.linspace(omni_radius_2d.min(), omni_radius_2d.max(), 10)
    plt.contour(rp_range, rp_range, omni_radius_2d, levels=contour_levels, 
                colors='white', alpha=0.5, linewidths=0.5)
    
    plt.tight_layout()
    plt.savefig('omni_radius_2d_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Visualization saved as 'omni_radius_2d_visualization.png'")


if __name__ == "__main__":
    main()
