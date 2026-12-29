"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control import MIN_V

VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.VisionState

ACTIVE_STATES = (VisionState.entering, VisionState.turning, VisionState.leaving)
ENABLED_STATES = (VisionState.enabled, VisionState.overriding, *ACTIVE_STATES)

_ENTERING_PRED_LAT_ACC_TH = 1.6  # Predicted Lat Acc threshold to trigger entering turn state.
_ABORT_ENTERING_PRED_LAT_ACC_TH = 1.4  # Predicted Lat Acc threshold to abort entering state if speed drops.

_TURNING_LAT_ACC_TH = 1.9  # Lat Acc threshold to trigger turning state.

_LEAVING_LAT_ACC_TH = 1.6  # Lat Acc threshold to trigger leaving turn state.
_FINISH_LAT_ACC_TH = 1.4  # Lat Acc threshold to trigger the end of the turn cycle.

_A_LAT_REG_MAX = 2.35  # Maximum lateral acceleration

_NO_OVERSHOOT_TIME_HORIZON = 2.  # s. Time to use for velocity desired based on a_target when not overshooting.

# Lookup table for the minimum smooth deceleration during the ENTERING state
# depending on the actual maximum absolute lateral acceleration predicted on the turn ahead.
_ENTERING_SMOOTH_DECEL_V = [-0.2, -0.6, -1.]  # min decel value allowed on ENTERING state
_ENTERING_SMOOTH_DECEL_BP = [1.6, 3.2, 5.]  # absolute value of lat acc ahead
_ENTERING_MAX_DECEL = -2.  # maximum kinematic decel allowed when overshooting a sharp turn ahead
_MIN_VELOCITY_FOR_CURVATURE = 3.  # m/s floor when recovering path curvature from decelerating model trajectory
_ACTUATOR_DELAY_HORIZON = 1.1  # s effective actuation + jerk-ramp lag accounted for in curve distance
_KINEMATIC_LOOKAHEAD_TIME = 5.  # s maximum lookahead horizon for hard kinematic braking
_MIN_DECEL_TIME_HORIZON = 1.  # s minimum settling time horizon for kinematic deceleration
_MIN_DECEL_DISTANCE = 5.  # m minimum braking distance floor

# Lookup table for the acceleration for the TURNING state
# depending on the current lateral acceleration of the vehicle.
_TURNING_ACC_V = [0.5, 0., -0.4]  # acc value
_TURNING_ACC_BP = [1.8, 2.45, 3.15]  # absolute value of current lat acc

_LEAVING_ACC = 0.5  # Conformable acceleration to regain speed while leaving a turn.


class SmartCruiseControlVision:
  v_target: float = 0
  a_target: float = 0.
  v_ego: float = 0.
  a_ego: float = 0.
  output_v_target: float = V_CRUISE_UNSET
  output_a_target: float = 0.

  def __init__(self):
    self.params = Params()
    self.frame = -1
    self.long_enabled = False
    self.long_override = False
    self.is_enabled = False
    self.is_active = False
    self.enabled = self.params.get_bool("SmartCruiseControlVision")
    self.v_cruise_setpoint = 0.

    self.state = VisionState.disabled
    self.current_lat_acc = 0.
    self.max_pred_lat_acc = 0.
    self.kinematic_decel = 0.

  def get_a_target_from_control(self) -> float:
    return self.a_target

  def get_v_target_from_control(self) -> float:
    if self.is_active:
      return max(max(self.v_target, MIN_V) + self.a_target * _NO_OVERSHOOT_TIME_HORIZON, MIN_V)

    return V_CRUISE_UNSET

  def _update_params(self) -> None:
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.enabled = self.params.get_bool("SmartCruiseControlVision")

  def _update_calculations(self, sm: messaging.SubMaster) -> None:
    if not self.long_enabled:
      return
    else:
      rate_plan = np.array(np.abs(sm['modelV2'].orientationRate.z))
      vel_plan = np.array(sm['modelV2'].velocity.x)
      pos_x = np.array(sm['modelV2'].position.x)

      self.current_lat_acc = self.v_ego ** 2 * abs(sm['controlsState'].curvature)

      # Evaluate predicted lateral acceleration at entry speed so future E2E trajectory
      # deceleration in a sharp turn ahead does not mask the curve before braking completes.
      v_plan_floor = np.maximum(vel_plan, _MIN_VELOCITY_FOR_CURVATURE)
      v_plan_ref = np.maximum(vel_plan[0], v_plan_floor) if len(vel_plan) else v_plan_floor
      predicted_lat_accels = (rate_plan * vel_plan) * (v_plan_ref / v_plan_floor) ** 2
      self.max_pred_lat_acc = float(np.percentile(predicted_lat_accels, 97)) if len(predicted_lat_accels) else 0.

      # get the maximum curve based on the current velocity
      v_ego = max(self.v_ego, 0.1)  # ensure a value greater than 0 for calculations
      max_curve = max(self.max_pred_lat_acc / (v_ego**2), 1e-6)

      # Get the target velocity for the maximum curve
      self.v_target = (_A_LAT_REG_MAX / max_curve) ** 0.5

      # Kinematic deceleration required when overshooting a high-lateral-accel curve point ahead
      self.kinematic_decel = 0.
      if self.max_pred_lat_acc > _A_LAT_REG_MAX and len(pos_x) == len(predicted_lat_accels):
        pos_t = np.array(sm['modelV2'].position.t)
        t_ok = (pos_t <= _KINEMATIC_LOOKAHEAD_TIME) if (len(pos_t) == len(pos_x) and pos_t[-1] > 0.) else np.ones_like(pos_x, dtype=bool)
        eff_lat_accels = np.minimum(predicted_lat_accels, self.max_pred_lat_acc)
        mask = (eff_lat_accels > _A_LAT_REG_MAX) & (pos_x > 1.) & t_ok
        if np.any(mask):
          v_curve = np.maximum(v_ego * np.sqrt(_A_LAT_REG_MAX / eff_lat_accels[mask]), MIN_V)
          d_avail = np.maximum(pos_x[mask] - v_ego * _ACTUATOR_DELAY_HORIZON,
                               np.maximum(v_ego * _MIN_DECEL_TIME_HORIZON, _MIN_DECEL_DISTANCE))
          decel_req = np.where(v_ego > v_curve, (v_curve ** 2 - v_ego ** 2) / (2. * d_avail), 0.)
          self.kinematic_decel = float(np.min(decel_req))

  def _update_state_machine(self) -> tuple[bool, bool]:
    # ENABLED, ENTERING, TURNING, LEAVING, OVERRIDING
    if self.state != VisionState.disabled:
      # longitudinal and feature disable always have priority in a non-disabled state
      if not self.long_enabled or not self.enabled:
        self.state = VisionState.disabled
      elif self.long_override:
        self.state = VisionState.overriding

      else:
        # ENABLED
        if self.state == VisionState.enabled:
          # Do not enter a turn control cycle if the speed is low.
          if self.v_ego <= MIN_V:
            pass
          # If significant lateral acceleration is predicted ahead, then move to Entering turn state.
          elif self.max_pred_lat_acc >= _ENTERING_PRED_LAT_ACC_TH:
            self.state = VisionState.entering

        # OVERRIDING
        elif self.state == VisionState.overriding:
          if not self.long_override:
            self.state = VisionState.enabled

        # ENTERING
        elif self.state == VisionState.entering:
          # Transition to Turning if current lateral acceleration is over the threshold.
          if self.current_lat_acc >= _TURNING_LAT_ACC_TH:
            self.state = VisionState.turning
          # Abort if the predicted lateral acceleration drops
          elif self.max_pred_lat_acc < _ABORT_ENTERING_PRED_LAT_ACC_TH:
            self.state = VisionState.enabled

        # TURNING
        elif self.state == VisionState.turning:
          # Transition to Leaving if current lateral acceleration drops below a threshold.
          if self.current_lat_acc <= _LEAVING_LAT_ACC_TH:
            self.state = VisionState.leaving

        # LEAVING
        elif self.state == VisionState.leaving:
          # Transition back to Turning if current lateral acceleration goes back over the threshold.
          if self.current_lat_acc >= _TURNING_LAT_ACC_TH:
            self.state = VisionState.turning
          # Finish if current lateral acceleration goes below a threshold.
          elif self.current_lat_acc < _FINISH_LAT_ACC_TH:
            self.state = VisionState.enabled

    # DISABLED
    elif self.state == VisionState.disabled:
      if self.long_enabled and self.enabled:
        if self.long_override:
          self.state = VisionState.overriding
        else:
          self.state = VisionState.enabled

    enabled = self.state in ENABLED_STATES
    active = self.state in ACTIVE_STATES

    return enabled, active

  def _update_solution(self) -> float:
    # DISABLED, ENABLED, OVERRIDING
    if self.state not in ACTIVE_STATES:
      # when not overshooting, calculate v_turn as the speed at the prediction horizon when following
      # the smooth deceleration.
      a_target = self.a_ego
    # ENTERING
    elif self.state == VisionState.entering:
      # Target smooth deceleration when far out, increasing to kinematic braking when overshooting a sharp turn ahead.
      smooth_decel = float(np.interp(self.max_pred_lat_acc, _ENTERING_SMOOTH_DECEL_BP, _ENTERING_SMOOTH_DECEL_V))
      a_target = float(np.clip(min(smooth_decel, self.kinematic_decel), _ENTERING_MAX_DECEL, _ENTERING_SMOOTH_DECEL_V[0]))
    # TURNING
    elif self.state == VisionState.turning:
      # When turning, provide a target acceleration comfortable for the lateral acceleration felt,
      # while continuing kinematic braking if a decreasing-radius apex ahead still exceeds _A_LAT_REG_MAX.
      a_target = float(np.interp(self.current_lat_acc, _TURNING_ACC_BP, _TURNING_ACC_V))
      if self.kinematic_decel < 0.:
        a_target = float(max(min(a_target, self.kinematic_decel), _ENTERING_MAX_DECEL))
    # LEAVING
    elif self.state == VisionState.leaving:
      # When leaving, we provide a comfortable acceleration to regain speed.
      a_target = _LEAVING_ACC
    else:
      raise NotImplementedError(f"SCC-V state not supported: {self.state}")

    return a_target

  def update(self, sm: messaging.SubMaster, long_enabled: bool, long_override: bool, v_ego: float, a_ego: float,
             v_cruise_setpoint: float) -> None:
    self.long_enabled = long_enabled
    self.long_override = long_override
    self.v_ego = v_ego
    self.a_ego = a_ego
    self.v_cruise_setpoint = v_cruise_setpoint

    self._update_params()
    self._update_calculations(sm)

    self.is_enabled, self.is_active = self._update_state_machine()
    self.a_target = self._update_solution()

    self.output_v_target = self.get_v_target_from_control()
    self.output_a_target = self.get_a_target_from_control()

    self.frame += 1
