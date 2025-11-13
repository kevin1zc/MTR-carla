import carla
import casadi as ca
import numpy as np

epsilon = 0.001

def precompute_parking_exit_path(carla_map, start_location: carla.Location, spacing: float = 0.12):
    start_wp = carla_map.get_waypoint(start_location, lane_type=carla.LaneType.Driving)
    path = []
    current_wp = start_wp

    for i in range(400):
        next_wps = current_wp.next(spacing)
        if not next_wps:
            break
        candidate = next_wps[0]
        if candidate.lane_type == carla.LaneType.Driving:
            current_wp = candidate
            path.append((current_wp.transform.location.x, current_wp.transform.location.y))
    return np.array(path)

def choose_ahead_waypoint(waypoints, pos, heading):
    rel = waypoints - pos
    fronts = rel.dot(heading) > 0
    try:
        ahead_wps = waypoints[fronts]
        dists = np.linalg.norm(ahead_wps - pos, axis=1)
        return ahead_wps, np.argmin(dists)
    except:
        return False, False

def calculate_terminal_deviation(predicted_destination, destination):
    return (predicted_destination[0] - destination[0])**2 + (predicted_destination[1] - destination[1])**2

def calculate_min_distance_do(current_position, predicted_trajs, k, ego_length=4.5, ego_width=2.0):
    obs_width = 2.0
    vehicle_half_widths = (ego_width + obs_width) / 2.0
    safety_margin = 0.5
    safe_distance = vehicle_half_widths + safety_margin
    sharpness = 3.0
    cost = 0.0

    for i in range(len(predicted_trajs)):
        dist_squared = (current_position[0] - predicted_trajs[i][k, 0])**2 + (current_position[1] - predicted_trajs[i][k, 1])**2
        dist = (dist_squared + epsilon)**0.5
        barrier = ca.exp(-sharpness * (dist - safe_distance))
        cost += barrier
    return cost


def calculate_longitudinal_collision_cost(ego_position, ego_heading, predicted_trajs, k, ego_speed, ego_length=4.5, ego_width=2.0):
    min_forward_distance = 5.0
    lateral_tolerance = 1.5
    sharpness = 1.5
    cost = 0.0
    
    for i in range(len(predicted_trajs)):
        obs_pos_k = predicted_trajs[i][k]
        rel_x = obs_pos_k[0] - ego_position[0]
        rel_y = obs_pos_k[1] - ego_position[1]
        forward_dist = rel_x * ego_heading[0] + rel_y * ego_heading[1]
        lateral_dist = ca.fabs(rel_x * ego_heading[1] - rel_y * ego_heading[0])
        in_lane_weight = ca.exp(-(lateral_dist / lateral_tolerance)**2)
        distance_barrier = ca.exp(-sharpness * (forward_dist - min_forward_distance))
        cost += in_lane_weight * distance_barrier
    return cost

def find_closest_waypoint(current_position, cx, cy):
    distances = np.sum((np.array([[current_position[0]], [current_position[1]]]) -
                        np.stack((cx, cy)))**2, axis=0)
    two_smallest_indices = np.argsort(distances)[:2]
    return (cx[two_smallest_indices[0]], cy[two_smallest_indices[0]],
            cx[two_smallest_indices[1]], cy[two_smallest_indices[1]])

def calculate_lateral_deviation(current_position, x_ref1, y_ref1, x_ref2, y_ref2):
    num = (y_ref2 - y_ref1) * current_position[0] - (x_ref2 - x_ref1) * current_position[1] + x_ref2 * y_ref1 - y_ref2 * x_ref1
    denom = np.sqrt((y_ref2 - y_ref1) ** 2 + (x_ref2 - x_ref1) ** 2)
    return num / denom if denom > 0.01 else 0

def distance_to_closest_waypoint(current_position, cx, cy):
    x_ref1, y_ref1, x_ref2, y_ref2 = find_closest_waypoint(current_position, cx, cy)
    return calculate_lateral_deviation(current_position, x_ref1, y_ref1, x_ref2, y_ref2)

def distance_to_next_closest_waypoint(current_position, cx, cy):
    return ((current_position[0] - cx)**2 + (current_position[1] - cy)**2) ** 0.5

