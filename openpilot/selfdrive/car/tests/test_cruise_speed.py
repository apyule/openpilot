import itertools
import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.common.parameterized import parameterized_class
from openpilot.common.params import Params
from openpilot.cereal import log
from openpilot.selfdrive.car.cruise import VCruiseHelper, V_CRUISE_MIN, V_CRUISE_MAX, V_CRUISE_INITIAL, IMPERIAL_INCREMENT
from openpilot.cereal import custom
from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.selfdrive.test.longitudinal_maneuvers.maneuver import Maneuver

ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type


def run_cruise_simulation(cruise, personality, t_end=20.):
  man = Maneuver(
    '',
    duration=t_end,
    initial_speed=max(cruise - 1., 0.0),
    lead_relevancy=True,
    initial_distance_lead=100,
    cruise_values=[cruise],
    prob_lead_values=[0.0],
    breakpoints=[0.],
    personality=personality,
  )
  valid, output = man.evaluate()
  assert valid
  return output[-1, 3]


@parameterized_class(("personality", "speed"), itertools.product(
                      log.LongitudinalPersonality.schema.enumerants, # personality
                      [5,35])) # speed
class TestCruiseSpeed(OpenpilotTestCase):
  personality: str
  speed: int

  def test_cruise_speed(self):
    print(f'Testing {self.speed} m/s')
    cruise_speed = float(self.speed)

    simulation_steady_state = run_cruise_simulation(cruise_speed, self.personality)
    self.assertAlmostEqual(simulation_steady_state, cruise_speed, delta=.01, msg=f'Did not reach {self.speed} m/s')


# TODO: test pcmCruise and pcmCruiseSpeed
@parameterized_class(('pcm_cruise', 'pcm_cruise_speed'), [(False, True)])
class TestVCruiseHelper(OpenpilotTestCase):
  pcm_cruise: bool
  pcm_cruise_speed: bool

  def setup_method(self):
    Params().put_bool("ClusterMatchedCruiseSpeed", False, block=True)
    self.CP = car.CarParams(pcmCruise=self.pcm_cruise)
    self.CP_SP = custom.CarParamsSP(pcmCruiseSpeed=self.pcm_cruise_speed)
    self.v_cruise_helper = VCruiseHelper(self.CP, self.CP_SP)
    self.reset_cruise_speed_state()

  def reset_cruise_speed_state(self):
    # Two resets previous cruise speed
    for _ in range(2):
      self.v_cruise_helper.update_v_cruise(car.CarState(cruiseState={"available": False}), enabled=False, is_metric=False)

  def enable(self, v_ego):
    # Simulates user pressing set with a current speed
    self.v_cruise_helper.initialize_v_cruise(car.CarState(vEgo=v_ego), V_CRUISE_INITIAL)

  def test_adjust_speed(self):
    """
    Asserts speed changes on falling edges of buttons.
    """

    self.enable(V_CRUISE_INITIAL * CV.KPH_TO_MS)

    for btn in (ButtonType.accelCruise, ButtonType.decelCruise):
      for pressed in (True, False):
        CS = car.CarState(cruiseState={"available": True})
        CS.buttonEvents = [ButtonEvent(type=btn, pressed=pressed)]

        self.v_cruise_helper.update_v_cruise(CS, enabled=True, is_metric=False)
        assert pressed == (self.v_cruise_helper.v_cruise_kph == self.v_cruise_helper.v_cruise_kph_last)

  def test_rising_edge_enable(self):
    """
    Some car interfaces may enable on rising edge of a button,
    ensure we don't adjust speed if enabled changes mid-press.
    """

    # NOTE: enabled is always one frame behind the result from button press in controlsd
    for enabled, pressed in ((False, False),
                             (False, True),
                             (True, False)):
      CS = car.CarState(cruiseState={"available": True})
      CS.buttonEvents = [ButtonEvent(type=ButtonType.decelCruise, pressed=pressed)]
      self.v_cruise_helper.update_v_cruise(CS, enabled=enabled, is_metric=False)
      if pressed:
        self.enable(V_CRUISE_INITIAL * CV.KPH_TO_MS)

      # Expected diff on enabling. Speed should not change on falling edge of pressed
      assert (not pressed) == (self.v_cruise_helper.v_cruise_kph == self.v_cruise_helper.v_cruise_kph_last)

  def test_resume_in_standstill(self):
    """
    Asserts we don't increment set speed if user presses resume/accel to exit cruise standstill.
    """

    self.enable(0)

    for standstill in (True, False):
      for pressed in (True, False):
        CS = car.CarState(cruiseState={"available": True, "standstill": standstill})
        CS.buttonEvents = [ButtonEvent(type=ButtonType.accelCruise, pressed=pressed)]
        self.v_cruise_helper.update_v_cruise(CS, enabled=True, is_metric=False)

        # speed should only update if not at standstill and button falling edge
        should_equal = standstill or pressed
        assert should_equal == (self.v_cruise_helper.v_cruise_kph == self.v_cruise_helper.v_cruise_kph_last)

  def test_set_gas_pressed(self):
    """
    Asserts pressing set while enabled with gas pressed sets
    the speed to the maximum of vEgo and current cruise speed.
    """

    for v_ego in np.linspace(0, 100, 101):
      self.reset_cruise_speed_state()
      self.enable(V_CRUISE_INITIAL * CV.KPH_TO_MS)

      # first decrement speed, then perform gas pressed logic
      expected_v_cruise_kph = self.v_cruise_helper.v_cruise_kph - IMPERIAL_INCREMENT
      expected_v_cruise_kph = max(expected_v_cruise_kph, v_ego * CV.MS_TO_KPH)  # clip to min of vEgo
      expected_v_cruise_kph = float(np.clip(round(expected_v_cruise_kph, 1), V_CRUISE_MIN, V_CRUISE_MAX))

      CS = car.CarState(vEgo=float(v_ego), gasPressed=True, cruiseState={"available": True})
      CS.buttonEvents = [ButtonEvent(type=ButtonType.decelCruise, pressed=False)]
      self.v_cruise_helper.update_v_cruise(CS, enabled=True, is_metric=False)

      # TODO: fix skipping first run due to enabled on rising edge exception
      if v_ego == 0.0:
        continue
      assert expected_v_cruise_kph == self.v_cruise_helper.v_cruise_kph

  def test_initialize_v_cruise(self):
    """
    Asserts allowed cruise speeds on enabling with SET.
    """

    for v_ego in np.linspace(0, 100, 101):
      self.reset_cruise_speed_state()
      assert not self.v_cruise_helper.v_cruise_initialized

      self.enable(float(v_ego))
      assert V_CRUISE_INITIAL <= self.v_cruise_helper.v_cruise_kph <= V_CRUISE_MAX
      assert self.v_cruise_helper.v_cruise_initialized

  def test_cluster_offset_disabled_by_default(self):
    """
    When ClusterMatchedCruiseSpeed is disabled (default), v_cruise_kph remains in physical speed
    space even when vEgoCluster is higher than vEgo.
    """
    assert not self.v_cruise_helper.cluster_matched_cruise
    CS = car.CarState(vEgo=57.0 * CV.KPH_TO_MS, vEgoCluster=60.0 * CV.KPH_TO_MS, cruiseState={"available": True})
    self.v_cruise_helper.initialize_v_cruise(CS, V_CRUISE_INITIAL)
    assert self.v_cruise_helper.v_cruise_kph == 57
    assert self.v_cruise_helper.v_cruise_cluster_kph == 57

    for _ in range(100):
      self.v_cruise_helper.update_v_cruise(CS, enabled=True, is_metric=True)
    assert self.v_cruise_helper.v_cruise_kph == 57
    assert self.v_cruise_helper.v_cruise_cluster_kph == 57

  def test_cluster_matched_cruise_set_and_increment(self):
    """
    When ClusterMatchedCruiseSpeed is enabled on non-PCM longitudinal cars, v_cruise_cluster_kph
    steps cleanly in cluster units while v_cruise_kph subtracts the learned cluster-to-vEgo offset.
    """
    self.v_cruise_helper.params.put_bool("ClusterMatchedCruiseSpeed", True, block=True)
    self.v_cruise_helper.read_custom_set_speed_params()

    CS = car.CarState(vEgo=57.0 * CV.KPH_TO_MS, vEgoCluster=60.0 * CV.KPH_TO_MS, cruiseState={"available": True})
    self.v_cruise_helper.initialize_v_cruise(CS, V_CRUISE_INITIAL)
    assert self.v_cruise_helper.v_cruise_cluster_kph == 60.0
    self.assertAlmostEqual(self.v_cruise_helper.v_cruise_kph, 57.0, places=2)

    for pressed in (True, False):
      CS_btn = car.CarState(vEgo=57.0 * CV.KPH_TO_MS, vEgoCluster=60.0 * CV.KPH_TO_MS, cruiseState={"available": True})
      CS_btn.buttonEvents = [ButtonEvent(type=ButtonType.accelCruise, pressed=pressed)]
      self.v_cruise_helper.update_v_cruise(CS_btn, enabled=True, is_metric=True)

    assert self.v_cruise_helper.v_cruise_cluster_kph == 61.0
    self.assertAlmostEqual(self.v_cruise_helper.v_cruise_kph, 58.0, places=2)

    # Gas-override SET clips to vEgoCluster
    for pressed in (True, False):
      CS_gas = car.CarState(vEgo=67.0 * CV.KPH_TO_MS, vEgoCluster=70.0 * CV.KPH_TO_MS, gasPressed=True, cruiseState={"available": True})
      CS_gas.buttonEvents = [ButtonEvent(type=ButtonType.decelCruise, pressed=pressed)]
      self.v_cruise_helper.update_v_cruise(CS_gas, enabled=True, is_metric=True)
    assert self.v_cruise_helper.v_cruise_cluster_kph == 70.0

  def test_cluster_matched_cold_start_and_min_floor(self):
    """
    Standstill cold start initializes with 0 offset, then converges cleanly once vEgo > 5 m/s
    while respecting V_CRUISE_MIN.
    """
    self.v_cruise_helper.params.put_bool("ClusterMatchedCruiseSpeed", True, block=True)
    self.v_cruise_helper.read_custom_set_speed_params()
    self.v_cruise_helper.v_cruise_min = V_CRUISE_MIN

    CS_stop = car.CarState(vEgo=0.0, vEgoCluster=0.0, standstill=True, cruiseState={"available": True})
    self.v_cruise_helper.initialize_v_cruise(CS_stop, V_CRUISE_INITIAL)
    assert self.v_cruise_helper.v_cruise_cluster_kph == float(V_CRUISE_INITIAL)
    assert self.v_cruise_helper.v_cruise_kph == float(V_CRUISE_INITIAL)

    # Converge +3 km/h cluster offset above 18 km/h
    CS_move = car.CarState(vEgo=27.0 * CV.KPH_TO_MS, vEgoCluster=30.0 * CV.KPH_TO_MS, cruiseState={"available": True})
    for _ in range(1500):
      self.v_cruise_helper.update_v_cruise(CS_move, enabled=True, is_metric=True)

    assert self.v_cruise_helper.v_cruise_cluster_kph == float(V_CRUISE_INITIAL)
    self.assertAlmostEqual(self.v_cruise_helper.v_cruise_kph, V_CRUISE_INITIAL - 3.0, delta=0.05)

    # Ensure physical v_cruise_kph never drops below V_CRUISE_MIN
    self.v_cruise_helper.v_cruise_cluster_kph = float(V_CRUISE_MIN + 1)
    self.v_cruise_helper.update_v_cruise(CS_move, enabled=True, is_metric=True)
    assert self.v_cruise_helper.v_cruise_kph == float(V_CRUISE_MIN)

  def test_cluster_matched_sla_non_pcm(self):
    """
    Non-PCM SLA updates v_cruise_cluster_kph to the posted speed limit while v_cruise_kph
    reflects the physical speed target when ClusterMatchedCruiseSpeed is enabled.
    """
    self.v_cruise_helper.params.put_bool("ClusterMatchedCruiseSpeed", True, block=True)
    self.v_cruise_helper.read_custom_set_speed_params()

    CS = car.CarState(vEgo=57.0 * CV.KPH_TO_MS, vEgoCluster=60.0 * CV.KPH_TO_MS, cruiseState={"available": True})
    self.v_cruise_helper.initialize_v_cruise(CS, V_CRUISE_INITIAL)

    lp_sp = custom.LongitudinalPlanSP()
    lp_sp.speedLimit.resolver.speedLimitValid = True
    lp_sp.speedLimit.resolver.speedLimitFinalLast = 50.0 * CV.KPH_TO_MS
    lp_sp.speedLimit.assist.state = custom.LongitudinalPlanSP.SpeedLimit.AssistState.active
    self.v_cruise_helper.update_speed_limit_assist(is_metric=True, LP_SP=lp_sp)
    self.v_cruise_helper.update_v_cruise(CS, enabled=True, is_metric=True)

    assert self.v_cruise_helper.v_cruise_cluster_kph == 50.0
    self.assertAlmostEqual(self.v_cruise_helper.v_cruise_kph, 47.0, places=2)

  def test_cluster_matched_ignored_on_pcm_cruise(self):
    """
    PCM-cruise platforms never apply the non-PCM cluster offset even if the param is set.
    """
    Params().put_bool("ClusterMatchedCruiseSpeed", True, block=True)
    pcm_helper = VCruiseHelper(car.CarParams(pcmCruise=True), custom.CarParamsSP(pcmCruiseSpeed=True))
    CS = car.CarState(
      vEgo=57.0 * CV.KPH_TO_MS,
      vEgoCluster=60.0 * CV.KPH_TO_MS,
      cruiseState={"available": True, "speed": 60.0 * CV.KPH_TO_MS, "speedCluster": 63.0 * CV.KPH_TO_MS},
    )
    pcm_helper.update_v_cruise(CS, enabled=True, is_metric=True)
    self.assertAlmostEqual(pcm_helper.v_cruise_kph, 60.0, places=2)
    self.assertAlmostEqual(pcm_helper.v_cruise_cluster_kph, 63.0, places=2)
