import numpy as np
import casadi as ca
import carla

from carla_api.mpc.helper_functions import (
    calculate_terminal_deviation, calculate_min_distance_do, calculate_longitudinal_collision_cost
)
from carla_api.mpc.kinematic_bicycle import bicycle_model
from carla_api.mpc.config import (
    N, dt, d_safe, d_safe_soft, DISTANCE_TO_STATIC_OBSTACLE_THRESHOLD,
    MAX_CONTROL_WHEEL_ANGLE, MAX_CONTROL_ACCELERATION, MAX_CONTROL_BRAKING,
    FINE_STEER_DOT_COEF, TERMINAL_COST_COEF, DOC_COST_COEF,
    WAYPOINT_TRACKING_COEF, SPEED_TRACKING_COEF, LONGITUDINAL_COLLISION_COEF,
    MAX_SPEED, DEBUG_PRINTS
)

class MpcController:
    def __init__(self, world, ego_vehicle, horizon=N, dt=dt):
        self.world = world
        self.carla_map = world.get_map()
        self.horizon = horizon
        self.opti = None
        self.dt = dt
        self.sol = None
        self.cost = None
        self.is_success = False
        self.X = None
        self.U = None
        self.control_buffer = {"acceleration": [0] * self.horizon, "wheel_angle": [0] * self.horizon}
        self.buffer_index = 0
        self.ego_vehicle = ego_vehicle
        
        ego_bbox = ego_vehicle.bounding_box.extent
        self.ego_length = ego_bbox.x * 2.0
        self.ego_width = ego_bbox.y * 2.0

        self.static_obstacles = [
            carla.CityObjectLabel.Buildings,
            carla.CityObjectLabel.Fences,
            carla.CityObjectLabel.Poles,
            carla.CityObjectLabel.TrafficSigns,
            carla.CityObjectLabel.TrafficLight,
            carla.CityObjectLabel.Walls,
            carla.CityObjectLabel.Static,
            carla.CityObjectLabel.Pedestrians,
        ]
        
        self.static_obstacles_soft = [
            carla.CityObjectLabel.GuardRail,
            carla.CityObjectLabel.Sidewalks,
            carla.CityObjectLabel.Vegetation,
        ]


    def reset_solver(self, x0, y0, yaw0, v0, obstacles, obstacles_soft, waypoints):
        self.waypoints = waypoints
        self.opti = ca.Opti()
        
        s_opts = {"max_cpu_time": 0.5, "print_level": 0}
        p_opts = {"expand": True, "print_time": False}
        self.opti.solver('ipopt', p_opts, s_opts)

        self.X = self.opti.variable(4, self.horizon + 1)
        self.U = self.opti.variable(2, self.horizon)
        
        self.opti.set_initial(self.X, np.tile([x0, y0, yaw0, v0], (self.horizon + 1, 1)).T)
        self.set_init_vehicle_state(x0, y0, yaw0, v0)
        


        for k in range(self.horizon):
            self.opti.subject_to(
                self.X[:, k + 1] == bicycle_model(self.X[:, k], self.U[:, k]))

            self.opti.subject_to(self.U[0, k] <= MAX_CONTROL_WHEEL_ANGLE)
            self.opti.subject_to(self.U[0, k] >= -MAX_CONTROL_WHEEL_ANGLE)
            self.opti.subject_to(self.U[1, k] <= MAX_CONTROL_ACCELERATION)
            self.opti.subject_to(self.U[1, k] >= MAX_CONTROL_BRAKING)
            self.opti.subject_to(self.X[3, k+1] <= MAX_SPEED + 0.5)
            
            # REMOVED: Hard obstacle avoidance constraints
            # These constraints force MPC to turn to avoid obstacles, which conflicts with
            # collision avoidance logic that should ONLY control speed, never steering.
            # Collision avoidance handles speed reduction, MPC should only follow waypoints.
            # 
            # If obstacles are detected, collision avoidance will reduce reference_speed,
            # which will cause MPC to slow down naturally without turning.
            #
            # obstacles_k = obstacles[k]
            # if obstacles_k.size:
            #     for i in range(obstacles_k.shape[0]):
            #         self.opti.subject_to(
            #             (self.X[0, k] - obstacles_k[i, 0])**2 + 
            #             (self.X[1, k] - obstacles_k[i, 1])**2 >= d_safe**2)
            #             
            # obstacles_k_soft = obstacles_soft[k]
            # if obstacles_k_soft.size:
            #     for i in range(obstacles_k_soft.shape[0]):
            #         self.opti.subject_to(
            #             (self.X[0, k] - obstacles_k_soft[i, 0])**2 + 
            #             (self.X[1, k] - obstacles_k_soft[i, 1])**2 >= d_safe_soft**2)

    def set_init_vehicle_state(self, x, y, yaw, v):
        self.opti.subject_to(self.X[:, 0] == ca.vertcat(x, y, yaw, v))

    def update_cost_function(self, destination, dyn_predicted_traj, reference_speed):
        self.cost = 0
        terminal_cost = TERMINAL_COST_COEF * calculate_terminal_deviation(
            self.X[:2, self.horizon-1], destination)
        self.cost += terminal_cost

        for k in range(self.horizon):
            if k < len(self.waypoints):
                waypoint_k = self.waypoints[k]
                center_deviation = (self.X[0, k] - waypoint_k[0])**2 + (self.X[1, k] - waypoint_k[1])**2
                self.cost += WAYPOINT_TRACKING_COEF * center_deviation

            speed_deviation = (self.X[3, k] - reference_speed)**2
            self.cost += SPEED_TRACKING_COEF * speed_deviation

            fine_steer_dot = 0
            if k > 0:
                fine_steer_dot = FINE_STEER_DOT_COEF * (self.U[0, k] - self.U[0, k - 1]) ** 2

            dyn_obs_collision_cost = DOC_COST_COEF * calculate_min_distance_do(
                self.X[:2, k], dyn_predicted_traj, k, self.ego_length, self.ego_width)

            ego_heading = ca.vertcat(ca.cos(self.X[2, k]), ca.sin(self.X[2, k]))
            longitudinal_collision_cost = LONGITUDINAL_COLLISION_COEF * \
                calculate_longitudinal_collision_cost(
                    self.X[:2, k], ego_heading, dyn_predicted_traj, k, self.X[3, k],
                    self.ego_length, self.ego_width)

            self.cost += fine_steer_dot + dyn_obs_collision_cost + longitudinal_collision_cost

        self.opti.minimize(self.cost)

    def solve(self):
        try:
            self.sol = self.opti.solve()
            self.is_success = True
            wheel_angle_, acceleration_ = self.get_controls_value()
            self.control_buffer["acceleration"] = self.control_buffer["acceleration"][1:] + [acceleration_]
            self.control_buffer["wheel_angle"] = self.control_buffer["wheel_angle"][1:] + [wheel_angle_]
            self.buffer_index = 0
        except Exception as e:
            import traceback
            if DEBUG_PRINTS:
                print(f"[MPC DEBUG] ✗ SOLVER FAILED: {e}")
                print(f"[MPC DEBUG] Full traceback:")
                traceback.print_exc()
            else:
                print(f"[MPC DEBUG] ✗ SOLVER FAILED: {e}")
            self.is_success = False

    def get_controls_value(self):
        if self.is_success:
            wheel_angle_ = self.sol.value(self.U[0, 0])
            acceleration_ = self.sol.value(self.U[1, 0])
        else:
            if self.buffer_index < self.horizon:
                acceleration_ = self.control_buffer["acceleration"][self.buffer_index]
                wheel_angle_ = self.control_buffer["wheel_angle"][self.buffer_index]
                self.buffer_index += 1
            else:
                raise Exception("Control buffer is empty.")
        return wheel_angle_, acceleration_

    def get_optimized_cost(self):
        return self.sol.value(self.cost)

   
    def get_static_obstacles(self, ego_predicted_traj):
        return self.get_static_obstacle_bbox(ego_predicted_traj)

    def get_static_obstacle_bbox(self, ego_predicted_traj):
        if not hasattr(self, '_cached_static_bbs'):
            self._cached_static_bbs = []
            for object_type in self.static_obstacles:
                type_bbs = self.world.get_level_bbs(object_type)
                for bb in type_bbs:
                    self._cached_static_bbs.append([bb.location.x, bb.location.y, bb.location.z])
            self._cached_static_bbs = np.array(self._cached_static_bbs) if self._cached_static_bbs else np.array([]).reshape(0, 3)
        
        bounding_boxes = []
        for k in range(ego_predicted_traj.shape[0]):
            bounding_boxes_at_k = []
            for bb_pos in self._cached_static_bbs:
                distance = np.linalg.norm(ego_predicted_traj[k, :2] - bb_pos[:2])
                if distance <= DISTANCE_TO_STATIC_OBSTACLE_THRESHOLD:
                    bounding_boxes_at_k.append(bb_pos)
            bounding_boxes.append(np.array(bounding_boxes_at_k))
        return bounding_boxes
        
    def get_static_obstacles_soft(self, ego_predicted_traj):
        return self.get_static_obstacle_bbox_soft(ego_predicted_traj)

    def get_static_obstacle_bbox_soft(self, ego_predicted_traj):
        if not hasattr(self, '_cached_static_bbs_soft'):
            self._cached_static_bbs_soft = []
            for object_type in self.static_obstacles_soft:
                type_bbs = self.world.get_level_bbs(object_type)
                for bb in type_bbs:
                    self._cached_static_bbs_soft.append([bb.location.x, bb.location.y, bb.location.z])
            self._cached_static_bbs_soft = np.array(self._cached_static_bbs_soft) if self._cached_static_bbs_soft else np.array([]).reshape(0, 3)
        
        bounding_boxes = []
        for k in range(ego_predicted_traj.shape[0]):
            bounding_boxes_at_k = []
            for bb_pos in self._cached_static_bbs_soft:
                distance = np.linalg.norm(ego_predicted_traj[k, :2] - bb_pos[:2])
                if distance <= DISTANCE_TO_STATIC_OBSTACLE_THRESHOLD:
                    bounding_boxes_at_k.append(bb_pos)
            bounding_boxes.append(np.array(bounding_boxes_at_k))
        return bounding_boxes


    @staticmethod
    def process_control_inputs(wheel_angle_rad, acceleration_m_s_2):
        if acceleration_m_s_2 == 0:
            throttle = 0
            brake = 0
        elif acceleration_m_s_2 < 0:
            throttle = 0
            brake = acceleration_m_s_2 / MAX_CONTROL_BRAKING
        else:
            throttle = acceleration_m_s_2 / MAX_CONTROL_ACCELERATION
            brake = 0
        steer = wheel_angle_rad / MAX_CONTROL_WHEEL_ANGLE
        return throttle, brake, steer
