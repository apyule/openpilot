"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import json
import math
import platform
from types import SimpleNamespace
from unittest.mock import MagicMock

from openpilot.cereal import custom
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.sunnypilot.selfdrive.controls.lib.smart_cruise_control.map_controller import R, SmartCruiseControlMap
from openpilot.common.test import OpenpilotTestCase

MapState = VisionState = custom.LongitudinalPlanSP.SmartCruiseControl.MapState


class TestSmartCruiseControlMap(OpenpilotTestCase):

  def setup_method(self):
    self.params = Params()
    self.mem_params = Params("/dev/shm/params") if platform.system() != "Darwin" else self.params
    self.reset_params()
    self.scc_m = SmartCruiseControlMap()
    self.sm = MagicMock()
    self.sm.__getitem__.return_value = SimpleNamespace(latitude=0.0, longitude=0.0)

  def reset_params(self):
    self.params.put_bool("SmartCruiseControlMap", True, block=True)

    self.params.put("MapTargetVelocities", "{}", block=True)

  def test_initial_state(self):
    assert self.scc_m.state == VisionState.disabled
    assert not self.scc_m.is_active
    assert self.scc_m.output_v_target == V_CRUISE_UNSET
    assert self.scc_m.output_a_target == 0.

  def test_system_disabled(self):
    self.params.put_bool("SmartCruiseControlMap", False, block=True)
    self.scc_m.enabled = self.params.get_bool("SmartCruiseControlMap")

    for _ in range(int(10. / DT_MDL)):
      self.scc_m.update(self.sm, True, False, 0., 0., 0.)
    assert self.scc_m.state == VisionState.disabled
    assert not self.scc_m.is_active

  def test_disabled(self):
    for _ in range(int(10. / DT_MDL)):
      self.scc_m.update(self.sm, False, False, 0., 0., 0.)
    assert self.scc_m.state == VisionState.disabled

  def test_transition_disabled_to_enabled(self):
    for _ in range(int(10. / DT_MDL)):
      self.scc_m.update(self.sm, True, False, 0., 0., 0.)
    assert self.scc_m.state == VisionState.enabled

  def test_moderate_curve(self):
    # Regression: `... / 2 * a` parsed as `(.../2)*a` instead of `.../(2*a)`,
    # making max_d ~11x too small so the moderate-curve branch never tripped.
    # v_ego=25, a_ego=0, tv=24: fixed max_d≈45m vs buggy ≈4m at a 40m waypoint.
    waypoint_lon_deg = (40.0 / R) * (180.0 / math.pi)
    self.mem_params.put("MapTargetVelocities",
                        json.dumps([{"latitude": 0.0, "longitude": waypoint_lon_deg, "velocity": 24.0}]), block=True)

    self.scc_m.update(self.sm, True, False, 25.0, 0.0, 30.0)

    self.assertAlmostEqual(self.scc_m.v_target, 24.0, delta=24.0 * 1e-6)

  def test_passed_behind_waypoint_and_sticky_lock_released(self):
    """Waypoints behind current travel bearing must not hold low speed after exiting an intersection."""
    behind_lon_deg = (-25.0 / R) * (180.0 / math.pi)  # 25 m West (behind eastbound car)
    ahead_lon_deg = (350.0 / R) * (180.0 / math.pi)   # 350 m East (far ahead)
    self.mem_params.put("MapTargetVelocities", json.dumps([
      {"latitude": 0.0, "longitude": behind_lon_deg, "velocity": 6.0},
      {"latitude": 0.0, "longitude": ahead_lon_deg, "velocity": 22.0},
    ]), block=True)

    gps = SimpleNamespace(latitude=0.0, longitude=0.0, bearingDeg=90.0, hasFix=True)
    self.sm.__getitem__.side_effect = lambda k: gps

    self.scc_m.update(self.sm, True, False, 15.0, 0.0, 20.0)
    self.scc_m.update(self.sm, True, False, 15.0, 0.0, 20.0)
    assert not self.scc_m.is_active
    assert self.scc_m.output_v_target == V_CRUISE_UNSET

  def test_vision_suppresses_straight_through_osm_junction_but_keeps_real_curves(self):
    """When modelV2 sees a straight path well past an OSM junction with no blinker, suppress false slowdown."""
    junction_lon_deg = (80.0 / R) * (180.0 / math.pi)
    self.mem_params.put("MapTargetVelocities",
                        json.dumps([{"latitude": 0.0, "longitude": junction_lon_deg, "velocity": 9.0}]), block=True)

    gps = SimpleNamespace(latitude=0.0, longitude=0.0, bearingDeg=90.0, hasFix=True)
    cs = SimpleNamespace(leftBlinker=False, rightBlinker=False)
    straight_mdl = SimpleNamespace(
      position=SimpleNamespace(x=[0.0, 75.0, 160.0]),
      velocity=SimpleNamespace(x=[25.0, 25.0, 25.0]),
      orientationRate=SimpleNamespace(z=[0.002, 0.003, 0.003]),  # pred_lat_acc ~ 0.075 m/s^2
      action=SimpleNamespace(desiredAcceleration=0.05),
    )
    self.sm.__getitem__.side_effect = lambda k: {'carState': cs, 'modelV2': straight_mdl}.get(k, gps)

    # 1. Dead-straight vision past 80 m junction (160 m reach) with no blinker -> suppressed
    self.scc_m.update(self.sm, True, False, 25.0, 0.0, 28.0)
    self.scc_m.update(self.sm, True, False, 25.0, 0.0, 28.0)
    assert not self.scc_m.is_active

    # 2. Driver turns blinker on to actually take the side road -> SCC-M engages
    cs.leftBlinker = True
    self.scc_m.update(self.sm, True, False, 25.0, 0.0, 28.0)
    assert self.scc_m.is_active
    self.assertAlmostEqual(self.scc_m.output_v_target, 9.0, delta=1e-5)

    # 3. Blinker off, but vision sees real curve ahead (pred_lat_acc = 2.0 m/s^2) -> SCC-M stays engaged
    cs.leftBlinker = False
    straight_mdl.orientationRate.z = [0.01, 0.08, 0.08]
    self.scc_m.update(self.sm, True, False, 25.0, 0.0, 28.0)
    assert self.scc_m.is_active
