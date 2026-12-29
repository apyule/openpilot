"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import json
import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import custom, log
from opendbc.car import structs
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_planner import A_CRUISE_MIN, A_FORCE_DECEL_MIN, LongitudinalPlanner
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import AccelBoostSP
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.vision_controller import (
  _ENTERING_SMOOTH_DECEL_BP,
  _ENTERING_SMOOTH_DECEL_V,
  VisionState,
)

LongitudinalPlanSourceSP = custom.LongitudinalPlanSP.LongitudinalPlanSource

PLANNER_SERVICES = [
  'carControl', 'carState', 'controlsState', 'radarState', 'modelV2', 'selfdriveState',
  'vehicleParameters', 'liveMapDataSP', 'carStateSP', 'selfdriveStateSP',
  'gpsLocationExternal', 'gpsLocation',
]


def _build_sm(v_ego: float = 14.0, v_cruise_kph: float = 50.0, e2e_accel: float = 0.5,
              curve_k: float = 0.0, curve_start_x: float = 25.0, force_decel: bool = False) -> dict:
  n = len(ModelConstants.T_IDXS)
  sm = {s: getattr(messaging.new_message(s), s) for s in PLANNER_SERVICES}

  cs = sm['carState']
  cs.vEgo = float(v_ego)
  cs.aEgo = 0.0
  cs.vCruise = float(v_cruise_kph)
  cs.vCruiseCluster = float(v_cruise_kph)
  cs.standstill = False

  cc = sm['carControl']
  cc.enabled = True
  cc.cruiseControl.override = False

  sd = sm['selfdriveState']
  sd.enabled = True
  sd.personality = log.LongitudinalPersonality.standard

  cts = sm['controlsState']
  cts.longControlState = LongCtrlState.pid
  cts.forceDecel = force_decel
  cts.curvature = 0.0

  mdl = sm['modelV2']
  mdl.init('leadsV3', 2)
  pos_x = [float((v_ego + 1.5) * t) for t in ModelConstants.T_IDXS]
  mdl.position.x = pos_x
  mdl.position.t = [float(t) for t in ModelConstants.T_IDXS]
  mdl.velocity.x = [float(v_ego) for _ in range(n)]
  mdl.orientationRate.z = [0.0 if x < curve_start_x else float(curve_k * v_ego) for x in pos_x]
  mdl.action.desiredAcceleration = float(e2e_accel)
  mdl.action.shouldStop = False

  sm['vehicleParameters'].roll = 0.0
  return sm


class TestLongitudinalPlannerCurveBraking(OpenpilotTestCase):
  def setup_method(self):
    self.params = Params()
    self.params.put_bool("SmartCruiseControlVision", True, block=True)
    self.params.put_bool("SmartCruiseControlMap", False, block=True)

    CP = structs.CarParams()
    CP.openpilotLongitudinalControl = True
    CP.longitudinalActuatorDelay = 0.5
    CP_SP = custom.CarParamsSP.new_message()

    self.planner = LongitudinalPlanner(CP, CP_SP, init_v=14.0, init_a=0.0, dt=DT_MDL)

  def test_sharp_curve_decelerates_past_a_cruise_min(self):
    """SCC-V sharp-bend braking must not be clamped to A_CRUISE_MIN (-0.5 m/s^2) when E2E lags."""
    # Sharp R=14m (k=0.07) bend 25m ahead while E2E still requests +0.2 m/s^2
    sm = _build_sm(v_ego=14.0, v_cruise_kph=50.0, e2e_accel=0.2, curve_k=0.07, curve_start_x=25.0)

    # Run ~1.5s (30 frames) so jerk-limited cruise deceleration ramps to SCC-V target
    for _ in range(30):
      self.planner.update(sm)

    assert self.planner.source == LongitudinalPlanSourceSP.sccVision
    assert self.planner.scc.vision.output_a_target <= -1.0
    assert self.planner.a_cruise <= -0.95
    assert self.planner.output_a_target <= -0.95

  def test_gentle_curve_respects_mild_scc_vision_decel(self):
    """Gentle SCC-V curves (decel milder than A_CRUISE_MIN) should follow SCC-V's smooth decel, not -0.5 or -1.2 m/s^2."""
    target_lat_acc = float(np.interp(-0.44, _ENTERING_SMOOTH_DECEL_V[::-1], _ENTERING_SMOOTH_DECEL_BP[::-1]))
    gentle_k = target_lat_acc / (14.0 ** 2)
    sm = _build_sm(v_ego=14.0, v_cruise_kph=54.0, e2e_accel=0.4, curve_k=gentle_k, curve_start_x=35.0)

    for _ in range(25):
      self.planner.update(sm)

    assert self.planner.source == LongitudinalPlanSourceSP.sccVision
    expected_scc_a = self.planner.scc.vision.output_a_target
    assert A_CRUISE_MIN < expected_scc_a < -0.35
    assert np.isclose(self.planner.output_a_target, expected_scc_a, atol=0.05)

  def test_normal_cruise_coastdown_stays_bounded_by_a_cruise_min(self):
    """Lowering set speed on a straight road still coasts down gently at A_CRUISE_MIN (-0.5 m/s^2)."""
    sm = _build_sm(v_ego=20.0, v_cruise_kph=50.0, e2e_accel=0.5, curve_k=0.0)
    self.planner.v_desired_filter.x = 20.0

    for _ in range(30):
      self.planner.update(sm)

    assert self.planner.source == LongitudinalPlanSourceSP.cruise
    assert np.isclose(self.planner.a_cruise, A_CRUISE_MIN, atol=1e-3)

  def test_force_decel_overrides_to_a_force_decel_min(self):
    sm = _build_sm(v_ego=14.0, v_cruise_kph=50.0, e2e_accel=0.5, curve_k=0.0, force_decel=True)

    for _ in range(30):
      self.planner.update(sm)

    assert np.isclose(self.planner.a_cruise, A_FORCE_DECEL_MIN, atol=1e-2)

  def test_accel_boost_gated_off_while_scc_vision_active(self):
    """When SCC-V is active (even with NoCurveSpeed returning 0.0), AccelBoost must not boost E2E gas."""
    # Warm up AccelBoost on a clear straight road where plan runs ahead of v_ego
    sm_straight = _build_sm(v_ego=14.0, v_cruise_kph=60.0, e2e_accel=0.2, curve_k=0.0)
    for _ in range(25):
      self.planner.update(sm_straight)
    assert self.planner.accel_boost.bias_filter.x > 0.05

    # Enter a curve: SCC-V becomes active and AccelBoost bias must drop immediately to 0.0
    sm_curve = _build_sm(v_ego=14.0, v_cruise_kph=60.0, e2e_accel=0.2, curve_k=0.04, curve_start_x=20.0)
    self.planner.update(sm_curve)
    self.planner.update(sm_curve)

    assert self.planner.scc.vision.is_active
    assert self.planner.accel_boost.bias_filter.x == 0.0

  def test_mpc_initial_state_uses_previous_planner_output_not_sp_target(self):
    """update_targets must not clobber self.output_a_target before mpc.set_cur_state and v_desired_filter integration."""
    self.planner.output_a_target = -0.15
    sm = _build_sm(v_ego=14.0, v_cruise_kph=50.0, e2e_accel=0.2, curve_k=0.07, curve_start_x=25.0)
    # Prime SCC-V to enabled, then reset output_a_target to -0.15 before entering frame
    self.planner.update(_build_sm(v_ego=14.0, v_cruise_kph=50.0, e2e_accel=0.2, curve_k=0.0))
    self.planner.output_a_target = -0.15

    self.planner.update(sm)
    # MPC x0[2] should reflect the previous planner output (-0.15), not SCC-V's instantaneous target (-1.8)
    assert np.isclose(self.planner.mpc.x0[2], -0.15, atol=1e-6)

  def test_scc_map_and_vision_roll_on_cap_without_modifying_get_cruise_accel(self):
    """SCC-M unlocks -1.2 m/s^2 decel and SCC-V leaving caps positive roll-on accel via update_targets."""
    sm = _build_sm(v_ego=14.0, v_cruise_kph=60.0, e2e_accel=0.8, curve_k=0.0)
    self.planner.update(sm)
    assert isinstance(self.planner.accel_boost, AccelBoostSP)

    # Simulate active SCC-M targeting 8.0 m/s (28.8 km/h) with valid GPS fix and blinker/turn: a_cruise_min drops to -1.2 m/s^2
    self.params.put_bool("SmartCruiseControlMap", True, block=True)
    self.params.put("MapTargetVelocities", json.dumps([{"latitude": 0.0, "longitude": 0.0, "velocity": 8.0}]), block=True)
    sm['gpsLocation'].hasFix = True
    sm['gpsLocationExternal'].hasFix = True
    sm['carState'].leftBlinker = True
    self.planner.scc.map.enabled = True
    self.planner.update_targets(sm, 14.0, 0.0, 16.67, A_CRUISE_MIN)  # disabled -> enabled
    v_target_map, a_min_map = self.planner.update_targets(sm, 14.0, 0.0, 16.67, A_CRUISE_MIN)  # enabled -> turning
    assert self.planner.source == LongitudinalPlanSourceSP.sccMap
    assert v_target_map == 8.0
    assert a_min_map == -1.2

    # Simulate SCC-V leaving state (+0.5 m/s^2 roll-on at v_ego=10 m/s while output_v_target=12 m/s):
    # v_cruise_target is bounded to v_ego + 0.5 so unmodified upstream get_cruise_accel caps accel at +0.5 m/s^2
    self.params.put_bool("SmartCruiseControlMap", False, block=True)
    self.planner.scc.map.enabled = False
    sm_vis = _build_sm(v_ego=10.0, v_cruise_kph=60.0, e2e_accel=0.8, curve_k=0.02, curve_start_x=10.0)
    self.planner.scc.vision.state = VisionState.turning
    sm_vis['controlsState'].curvature = 1.25 / (10.0 ** 2)
    v_target_vis, a_min_vis = self.planner.update_targets(sm_vis, 10.0, 0.0, 16.67, A_CRUISE_MIN)
    assert self.planner.scc.vision.state == VisionState.leaving
    assert self.planner.source == LongitudinalPlanSourceSP.sccVision
    assert a_min_vis == A_CRUISE_MIN
    assert np.isclose(v_target_vis - 10.0, 0.5, atol=1e-6)
