import json
import math
import platform
import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.navd.helpers import Coordinate
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V

MapState = VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.MapState

ACTIVE_STATES = (MapState.turning, )
ENABLED_STATES = (MapState.enabled, MapState.overriding, *ACTIVE_STATES)

R = 6373000.0  # approximate radius of earth in meters
TO_RADIANS = math.pi / 180
TO_DEGREES = 180 / math.pi
TARGET_JERK = -0.6  # m/s^3 There's some jounce limits that are not consistent so we're fudging this some
TARGET_ACCEL = -1.2  # m/s^2 should match up with the long planner limit
TARGET_OFFSET = 1.0  # seconds - This controls how soon before the curve you reach the target velocity. It also helps
                     # reach the target velocity when inaccuracies in the distance modeling logic would cause overshoot.
                     # The value is multiplied against the target velocity to determine the additional distance. This is
                     # done to keep the distance calculations consistent but results in the offset actually being less
                     # time than specified depending on how much of a speed differential there is between v_ego and the
                     # target velocity.
HYST_DISTANCE = 5.0  # meters of braking-distance hysteresis for the currently active target point
MAX_BEHIND_FILTER_DIST = 100.0  # meters within which waypoints behind current travel bearing are skipped
VISION_CORROBORATION_REACH_RATIO = 0.9  # require modelV2 trajectory to extend past waypoint before suppressing
VISION_STRAIGHT_LAT_ACC_TH = 0.65  # m/s^2 max predicted lateral accel considered straight by vision
VISION_BRAKING_ACCEL_TH = -0.4  # m/s^2 E2E desired accel below which junction slowdown is corroborated
MIN_VELOCITY_FOR_CURVATURE = 3.0  # m/s floor when recovering path curvature from model trajectory


def velocities_from_param(param: str, params: Params):
  if params is None:
    params = Params()

  json_str = params.get(param)
  if json_str is None:
    return None

  velocities = json.loads(json_str)

  return velocities


def calculate_accel(t, target_jerk, a_ego):
  return a_ego + target_jerk * t


def calculate_velocity(t, target_jerk, a_ego, v_ego):
  return v_ego + a_ego * t + target_jerk/2 * (t ** 2)


def calculate_distance(t, target_jerk, a_ego, v_ego):
  return t * v_ego + a_ego/2 * (t ** 2) + target_jerk/6 * (t ** 3)


# points should be in radians
# output is meters
def distance_to_point(ax, ay, bx, by):
  a = math.sin((bx-ax)/2)*math.sin((bx-ax)/2) + math.cos(ax) * math.cos(bx)*math.sin((by-ay)/2)*math.sin((by-ay)/2)
  c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

  return R * c  # in meters


def is_point_ahead(ax, ay, bx, by, bearing_deg: float) -> bool:
  dn = bx - ax
  de = (by - ay) * math.cos(ax)
  brg_rad = bearing_deg * TO_RADIANS
  return (dn * math.cos(brg_rad) + de * math.sin(brg_rad)) >= 0.0


class SmartCruiseControlMap:
  v_target: float = 0
  a_target: float = 0.
  v_ego: float = 0.
  a_ego: float = 0.
  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.

  def __init__(self):
    self.params = Params()
    self.mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else self.params
    self.enabled = self.params.get_bool("SmartCruiseControlMap")
    self.long_enabled = False
    self.long_override = False
    self.is_enabled = False
    self.is_active = False
    self.state = MapState.disabled
    self.v_cruise = 0
    self.target_lat = 0.0
    self.target_lon = 0.0
    self.frame = -1

    self.gps_location_service = get_gps_location_service(self.params)
    self.last_position = Coordinate(0.0, 0.0)
    self.target_velocities = velocities_from_param("MapTargetVelocities", self.mem_params) or []

  def get_v_target_from_control(self) -> float:
    if self.is_active:
      return max(self.v_target, MIN_V)

    return V_CRUISE_UNSET

  def get_a_target_from_control(self) -> float:
    return self.a_ego

  def update_params(self):
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("SmartCruiseControlMap")

  @staticmethod
  def _extract_vision_context(sm: messaging.SubMaster) -> tuple[float, float, float, bool]:
    cs = sm['carState']
    blinker_on = bool(getattr(cs, 'leftBlinker', False) or getattr(cs, 'rightBlinker', False))

    mdl = sm['modelV2']
    pos = getattr(mdl, 'position', None)
    pos_x = getattr(pos, 'x', None) if pos is not None else None
    if not pos_x:
      return 0.0, 0.0, 0.0, blinker_on

    vision_reach_x = float(pos_x[-1])
    rate_plan = np.abs(np.array(mdl.orientationRate.z, dtype=float))
    vel_plan = np.array(mdl.velocity.x, dtype=float)
    vision_pred_lat_acc = 0.0
    if len(rate_plan) and len(rate_plan) == len(vel_plan):
      v_floor = np.maximum(vel_plan, MIN_VELOCITY_FOR_CURVATURE)
      v_ref = np.maximum(vel_plan[0], v_floor)
      pred_lat_accels = (rate_plan * vel_plan) * (v_ref / v_floor) ** 2
      vision_pred_lat_acc = float(np.percentile(pred_lat_accels, 97))

    action = getattr(mdl, 'action', None)
    mdl_accel = float(getattr(action, 'desiredAcceleration', 0.0)) if action is not None else 0.0
    return vision_reach_x, vision_pred_lat_acc, mdl_accel, blinker_on

  def update_calculations(self, sm: messaging.SubMaster) -> None:
    gps = sm[self.gps_location_service]
    if not getattr(gps, 'hasFix', True):
      self.v_target = 0.0
      self.target_lat = 0.0
      self.target_lon = 0.0
      return

    self.last_position = Coordinate(gps.latitude, gps.longitude)
    lat = self.last_position.latitude
    lon = self.last_position.longitude
    lat_rad = lat * TO_RADIANS
    lon_rad = lon * TO_RADIANS

    raw_bearing = getattr(gps, 'bearingDeg', None)
    bearing_deg = float(raw_bearing) if (raw_bearing is not None and self.v_ego > MIN_V) else None

    self.target_velocities = velocities_from_param("MapTargetVelocities", self.mem_params) or []

    if self.last_position is None or not self.target_velocities:
      self.v_target = 0.0
      self.target_lat = 0.0
      self.target_lon = 0.0
      return

    vision_reach_x, vision_pred_lat_acc, mdl_accel, blinker_on = self._extract_vision_context(sm)

    min_dist = 1000
    min_idx = 0
    distances = []

    # find our location in the path
    for i in range(len(self.target_velocities)):
      target_velocity = self.target_velocities[i]
      tlat = target_velocity["latitude"]
      tlon = target_velocity["longitude"]
      d = distance_to_point(lat_rad, lon_rad, tlat * TO_RADIANS, tlon * TO_RADIANS)
      distances.append(d)
      if d < min_dist:
        min_dist = d
        min_idx = i

    # skip past closest waypoint(s) if we have already passed them along our heading
    if bearing_deg is not None:
      while min_idx < len(self.target_velocities) and distances[min_idx] < MAX_BEHIND_FILTER_DIST:
        wp = self.target_velocities[min_idx]
        if is_point_ahead(lat_rad, lon_rad, wp["latitude"] * TO_RADIANS, wp["longitude"] * TO_RADIANS, bearing_deg):
          break
        min_idx += 1

    # only look at values from our current position forward
    forward_points = self.target_velocities[min_idx:]
    forward_distances = distances[min_idx:]

    # find velocities that we are within the distance we need to adjust for
    valid_velocities = []
    for i in range(len(forward_points)):
      target_velocity = forward_points[i]
      tlat = target_velocity["latitude"]
      tlon = target_velocity["longitude"]
      tv = target_velocity["velocity"]
      if tv > self.v_ego:
        continue

      d = forward_distances[i]
      if bearing_deg is not None and d < MAX_BEHIND_FILTER_DIST:
        if not is_point_ahead(lat_rad, lon_rad, tlat * TO_RADIANS, tlon * TO_RADIANS, bearing_deg):
          continue

      # Suppress false OSM junction / way-split kinks when vision clearly sees a straight path past the waypoint
      if (vision_reach_x > 0.0 and not blinker_on and d < VISION_CORROBORATION_REACH_RATIO * vision_reach_x and
          vision_pred_lat_acc < VISION_STRAIGHT_LAT_ACC_TH and mdl_accel > VISION_BRAKING_ACCEL_TH):
        continue

      a_diff = (self.a_ego - TARGET_ACCEL)
      accel_t = abs(a_diff / TARGET_JERK)
      min_accel_v = calculate_velocity(accel_t, TARGET_JERK, self.a_ego, self.v_ego)

      max_d = 0
      if tv > min_accel_v:
        # calculate time needed based on target jerk
        a = 0.5 * TARGET_JERK
        b = self.a_ego
        c = self.v_ego - tv
        t_a = -1 * ((b**2 - 4 * a * c) ** 0.5 + b) / (2 * a)
        t_b = ((b**2 - 4 * a * c) ** 0.5 - b) / (2 * a)
        if not isinstance(t_a, complex) and t_a > 0:
          t = t_a
        else:
          t = t_b
        if isinstance(t, complex):
          continue

        max_d = max_d + calculate_distance(t, TARGET_JERK, self.a_ego, self.v_ego)
      else:
        t = accel_t
        max_d = calculate_distance(t, TARGET_JERK, self.a_ego, self.v_ego)

        # calculate additional time needed based on target accel
        t = abs((min_accel_v - tv) / TARGET_ACCEL)
        max_d += calculate_distance(t, 0, TARGET_ACCEL, min_accel_v)

      hyst = HYST_DISTANCE if (tlat == self.target_lat and tlon == self.target_lon and tv == self.v_target) else 0.0
      if d < max_d + tv * TARGET_OFFSET + hyst:
        valid_velocities.append((float(tv), tlat, tlon))

    # Find the smallest velocity we need to adjust for
    min_v = 100.0
    target_lat = 0.0
    target_lon = 0.0
    for tv, wlat, wlon in valid_velocities:
      if tv < min_v:
        min_v = tv
        target_lat = wlat
        target_lon = wlon

    self.v_target = min_v
    self.target_lat = target_lat
    self.target_lon = target_lon

  def _update_state_machine(self) -> tuple[bool, bool]:
    # ENABLED, TURNING
    if self.state != MapState.disabled:
      if not self.long_enabled or not self.enabled:
        self.state = MapState.disabled
      elif self.long_override:
        self.state = MapState.overriding

      else:
        # ENABLED
        if self.state == MapState.enabled:
          if self.v_cruise > self.v_target != 0:
            self.state = MapState.turning

        # TURNING
        elif self.state == MapState.turning:
          if self.v_cruise <= self.v_target or self.v_target == 0:
            self.state = MapState.enabled

        # OVERRIDING
        elif self.state == MapState.overriding:
          if not self.long_override:
            if self.v_cruise > self.v_target != 0:
              self.state = MapState.turning
            else:
              self.state = MapState.enabled

    # DISABLED
    elif self.state == MapState.disabled:
      if self.long_enabled and self.enabled:
        if self.long_override:
          self.state = MapState.overriding
        else:
          self.state = MapState.enabled

    enabled = self.state in ENABLED_STATES
    active = self.state in ACTIVE_STATES

    return enabled, active

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego, a_ego, v_cruise) -> None:
    self.long_enabled = long_enabled
    self.long_override = long_override
    self.v_ego = v_ego
    self.a_ego = a_ego
    self.v_cruise = v_cruise

    self.update_params()
    self.update_calculations(sm)

    self.is_enabled, self.is_active = self._update_state_machine()

    self.output_v_target = self.get_v_target_from_control()
    self.output_a_target = self.get_a_target_from_control()

    self.frame += 1
