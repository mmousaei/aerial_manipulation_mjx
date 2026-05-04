import numpy as np
import casadi as cs
import os

from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel


class MPCController:
    def __init__(self, params):
        """
        Initialize the MPC controller for hexarotor.

        Parameters:
        -----------
        params: Dictionary containing system parameters such as inertia, mass, gravity, etc.
        """
        self.params = params
        self.dt = params["dt"]
        self.previous_control = np.zeros(6)  # Store the previous control input

        # Build the full hexarotor model
        self.model = self.build_full_hexarotor_model()

        # Set up horizon
        self.horizon = params["horizon"]
        self.ocp_solver = self.build_acados_ocp_solver()
        self.initialized = True

    def update_parameters(self, new_params):
        """Update MPC parameters and rebuild solver."""
        self.params = new_params.copy()
        self.__init__(self.params)

    def build_full_hexarotor_model(self):
        """
        Build a 6-DoF hexarotor model in CasADi.

        State vector x = [ px, py, pz, vx, vy, vz, phi, theta, psi, p, q, r ]
            px, py, pz : position in world frame
            vx, vy, vz : velocity in world frame
            phi, theta, psi : roll, pitch, yaw (Euler angles)
            p, q, r : angular rates in body frame

        Control vector u = [ Fx, Fy, Fz, tau_x, tau_y, tau_z ]
            Fx, Fy, Fz : forces in body frame
            tau_x, tau_y, tau_z : torques about body axes
        """
        # Extract parameters
        I_xx, I_yy, I_zz = self.params["inertia"]   # moments of inertia
        mass = self.params["mass"]
        g    = self.params["gravity"]

        # Define CasADi variables
        x = cs.MX.sym("x", 12)     # state
        u = cs.MX.sym("u", 6)      # control
        xdot = cs.MX.sym("xdot", 12)  # for implicit form

        # Extract states for readability
        px    = x[0]
        py    = x[1]
        pz    = x[2]
        vx    = x[3]
        vy    = x[4]
        vz    = x[5]
        phi   = x[6]   # roll
        theta = x[7]   # pitch
        psi   = x[8]   # yaw
        p_    = x[9]   # roll rate
        q_    = x[10]  # pitch rate
        r_    = x[11]  # yaw rate

        # Extract controls for readability
        Fx    = u[0]
        Fy    = u[1]
        Fz    = u[2]
        tau_x = u[3]
        tau_y = u[4]
        tau_z = u[5]

        # -- Position derivatives
        px_dot = vx
        py_dot = vy
        pz_dot = vz

        # -- Velocity derivatives (with proper gravity projection via rotation matrix)
        # Convert Euler angles to rotation matrix for proper gravity projection
        c_phi = cs.cos(phi)
        s_phi = cs.sin(phi)
        c_theta = cs.cos(theta)
        s_theta = cs.sin(theta)
        c_psi = cs.cos(psi)
        s_psi = cs.sin(psi)
        
        # Rotation matrix from body to world frame
        R = cs.vertcat(
            cs.horzcat(c_theta*c_psi, s_phi*s_theta*c_psi - c_phi*s_psi, c_phi*s_theta*c_psi + s_phi*s_psi),
            cs.horzcat(c_theta*s_psi, s_phi*s_theta*s_psi + c_phi*c_psi, c_phi*s_theta*s_psi - s_phi*c_psi),
            cs.horzcat(-s_theta, s_phi*c_theta, c_phi*c_theta)
        )
        
        # Gravity vector in world frame
        g_world = cs.vertcat(0, 0, g)
        
        # Transform body forces to world frame and subtract gravity
        F_world = R @ cs.vertcat(Fx, Fy, Fz)
        vx_dot = F_world[0] / mass
        vy_dot = F_world[1] / mass  
        vz_dot = F_world[2] / mass - g

        # -- Euler angle kinematics
        phi_dot = p_ + q_ * cs.sin(phi)*cs.tan(theta) + r_ * cs.cos(phi)*cs.tan(theta)
        theta_dot = q_ * cs.cos(phi) - r_ * cs.sin(phi)
        psi_dot = q_ * cs.sin(phi)/cs.cos(theta) + r_ * cs.cos(phi)/cs.cos(theta)

        # -- Angular rates
        p_dot = (1.0 / I_xx) * (tau_x + (I_yy - I_zz)*q_*r_)
        q_dot = (1.0 / I_yy) * (tau_y + (I_zz - I_xx)*p_*r_)
        r_dot = (1.0 / I_zz) * (tau_z + (I_xx - I_yy)*p_*q_)

        # Collect the explicit dynamics f(x,u)
        f_expl = cs.vertcat(
            px_dot,
            py_dot,
            pz_dot,
            vx_dot,
            vy_dot,
            vz_dot,
            phi_dot,
            theta_dot,
            psi_dot,
            p_dot,
            q_dot,
            r_dot
        )

        # Implicit form: xdot - f_expl = 0
        f_impl = xdot - f_expl

        # Build AcadosModel
        model = AcadosModel()
        model.f_expl_expr = f_expl
        model.f_impl_expr = f_impl
        model.x = x
        model.xdot = xdot
        model.u = u
        model.name = "full_hexarotor_model"

        return model

    def build_acados_ocp_solver(self):
        """
        Build the ACADOS OCP solver for the hexarotor.
        """
        params = self.params
        ocp = AcadosOcp()
        ocp.model = self.model

        # Horizon length
        ocp.dims.N = self.horizon
        ocp.solver_options.tf = self.dt * self.horizon

        # Initialize the initial condition constraint
        ocp.constraints.x0 = np.zeros(12)

        # Cost weighting matrices
        Q = np.diag([
            params['tracking_weight_pos'],    # px
            params['tracking_weight_pos'],    # py
            params['tracking_weight_pos']/2,    # pz
            params['tracking_weight_vel'],    # vx
            params['tracking_weight_vel'],    # vy
            params['tracking_weight_vel'],    # vz
            params['tracking_weight_att'],    # phi
            params['tracking_weight_att'],    # theta
            params['tracking_weight_att'],    # psi
            params['tracking_weight_ang_vel'],# p
            params['tracking_weight_ang_vel'],# q
            params['tracking_weight_ang_vel'] # r
        ])

        R = np.diag([
            params['control_weight'],  # Fx
            params['control_weight'],  # Fy
            params['control_weight'],  # Fz
            params['control_weight']*40,  # tau_x
            params['control_weight']*40,  # tau_y
            params['control_weight']*40   # tau_z
        ])
        
        Q_terminal = np.diag([
            params['tracking_weight_pos'],    # px
            params['tracking_weight_pos'],    # py
            params['tracking_weight_pos']/2,    # pz
            params['tracking_weight_vel'],    # vx
            params['tracking_weight_vel'],    # vy
            params['tracking_weight_vel'],    # vz
            params['tracking_weight_att']/2,    # phi
            params['tracking_weight_att']/2,    # theta
            params['tracking_weight_att']/2,    # psi
            params['tracking_weight_ang_vel'],# p
            params['tracking_weight_ang_vel'],# q
            params['tracking_weight_ang_vel'] # r
        ]) * params['terminal_weight']

        # Combined W for [x;u]
        W = np.block([
            [Q, np.zeros((12, 6))],
            [np.zeros((6, 12)), R]
        ])
        ocp.cost.W = W

        # Terminal cost matrix
        ocp.cost.W_e = Q_terminal

        # Vx, Vu define how we pick (x,u) into the cost function
        ocp.cost.Vx = np.eye(18)[:, :12]   # first 12 columns map to state
        ocp.cost.Vu = np.eye(18)[:, 12:]   # last 6 columns map to control

        # Terminal state tracking matrix
        ocp.cost.Vx_e = np.eye(12)  # Maps 12D state to cost

        # Reference (yref), dimension 18
        ocp.cost.yref = np.zeros(18)
        # Terminal reference state (desired final state)
        ocp.cost.yref_e = np.zeros(12)

        # Control constraints
        max_force = params['max_force']
        max_torque = params['max_torque']
        ocp.constraints.lbu = np.array([-max_force, -max_force, 0,
                                        -max_torque, -max_torque, -max_torque])
        ocp.constraints.ubu = np.array([ max_force,  max_force,  12*max_force,
                                         max_torque,  max_torque,  max_torque])
        ocp.constraints.idxbu = np.arange(6)

        # Solver options
        ocp.solver_options.qp_solver = 'FULL_CONDENSING_HPIPM'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'
        ocp.solver_options.nlp_solver_type = 'SQP_RTI'

        # Create the solver
        ocp_solver = AcadosOcpSolver(ocp)
        return ocp_solver

    def compute_control(self, state, target_state, initial_guess=None):
        """
        Compute the control input using ACADOS OCP solver.

        Parameters:
        -----------
        state: current 12D state
        target_state: desired 12D reference
        initial_guess: a 6D guess for the controls (Fx,Fy,Fz,Tx,Ty,Tz) across the horizon

        Returns:
        --------
        u_opt: 6D control input
        """
        if not self.initialized:
            # If solver isn't built, return zero control
            return np.zeros(6)
        
        # We'll build an attitude-dependent feedforward guess below once target orientation is known

        if len(state) == 12:
            # Force the solver to treat x0 == state at stage 0
            self.ocp_solver.set(0, "lbx", state)
            self.ocp_solver.set(0, "ubx", state)
        
        # Set the initial condition
        self.ocp_solver.set(0, "x", state)

        # Build a reference for each stage in the horizon (attitude-dependent feedforward)
        mass = self.params["mass"]
        g = self.params["gravity"]
        phi, theta, psi = target_state[6], target_state[7], target_state[8]
        # Rotation (body -> world) matching the dynamics model (lines ~95-99)
        c_phi = np.cos(phi); s_phi = np.sin(phi)
        c_theta = np.cos(theta); s_theta = np.sin(theta)
        c_psi = np.cos(psi); s_psi = np.sin(psi)
        R = np.array([
            [c_theta*c_psi,               s_phi*s_theta*c_psi - c_phi*s_psi,  c_phi*s_theta*c_psi + s_phi*s_psi],
            [c_theta*s_psi,               s_phi*s_theta*s_psi + c_phi*c_psi,  c_phi*s_theta*s_psi - s_phi*c_psi],
            [-s_theta,                    s_phi*c_theta,                      c_phi*c_theta                   ],
        ])
        # Feedforward forces to hold position at non-zero attitude: R @ u_ff = [0,0,m*g] -> u_ff = R^T [0,0,m*g]
        u_ff_forces = R.T @ np.array([0.0, 0.0, mass * g])
        nominal_hover = np.array([u_ff_forces[0], u_ff_forces[1], u_ff_forces[2], 0.0, 0.0, 0.0])

        # If no initial guess provided, use the feedforward as the warm-start
        if initial_guess is None:
            initial_guess = nominal_hover.copy()
        # Also compute a stage-0 feedforward using the CURRENT orientation to remove startup bias
        phi0, theta0, psi0 = state[6], state[7], state[8]
        c_phi0 = np.cos(phi0); s_phi0 = np.sin(phi0)
        c_theta0 = np.cos(theta0); s_theta0 = np.sin(theta0)
        c_psi0 = np.cos(psi0); s_psi0 = np.sin(psi0)
        R0 = np.array([
            [c_theta0*c_psi0,                 s_phi0*s_theta0*c_psi0 - c_phi0*s_psi0,  c_phi0*s_theta0*c_psi0 + s_phi0*s_psi0],
            [c_theta0*s_psi0,                 s_phi0*s_theta0*s_psi0 + c_phi0*c_psi0,  c_phi0*s_theta0*s_psi0 - s_phi0*c_psi0],
            [-s_theta0,                       s_phi0*c_theta0,                          c_phi0*c_theta0                       ],
        ])
        u_ff0 = R0.T @ np.array([0.0, 0.0, mass * g])

        # Stage 0: use current-attitude feedforward; Later stages: use target-attitude feedforward
        yref0 = np.concatenate([target_state, np.array([u_ff0[0], u_ff0[1], u_ff0[2], 0.0, 0.0, 0.0])])
        self.ocp_solver.set(0, "yref", yref0)
        self.ocp_solver.set(0, "u", initial_guess)

        for i in range(1, self.horizon):
            self.ocp_solver.set(i, "yref", np.concatenate([target_state, nominal_hover]))
            self.ocp_solver.set(i, "u", initial_guess)

        # Update the terminal cost reference
        self.ocp_solver.set(self.horizon, "yref", target_state)
        
        # Solve the OCP
        status = self.ocp_solver.solve()
        if status != 0:
            print(f"[ACADOS] solver returned status {status}, using previous control.")
            return self.previous_control

        # Extract the first control
        u_opt = np.array(self.ocp_solver.get(0, "u"))
        self.previous_control = u_opt.copy()
        return u_opt

    def mpc_control(self, current_state, desired_state):
        """
        Interface method compatible with the existing LQR controller.
        
        Parameters:
        -----------
        current_state: 12D state [pos(3), vel(3), euler(3), ang_vel(3)]
        desired_state: 12D desired state
        
        Returns:
        --------
        control: 6D control input [Fx, Fy, Fz, tau_x, tau_y, tau_z]
        """
        return self.compute_control(current_state, desired_state)
