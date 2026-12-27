import itertools
import numpy as np

from openpilot.common.test import OpenpilotTestCase
from openpilot.common.parameterized import parameterized_class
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

  def test_cluster_offset_set_and_increments(self):
    """
    Asserts vCruiseCluster tracks integer dash set speed while physical vCruise
    subtracts the filtered (vEgoCluster - vEgo) offset.
    """
    self.reset_cruise_speed_state()
    CS_init = car.CarState(
      vEgo=57.0 * CV.KPH_TO_MS,
      vEgoCluster=60.0 * CV.KPH_TO_MS,
      cruiseState={"available": True},
    )
    self.v_cruise_helper.initialize_v_cruise(CS_init, V_CRUISE_INITIAL)
    assert self.v_cruise_helper.v_cruise_cluster_kph == 60.0
    self.assertAlmostEqual(self.v_cruise_helper.v_cruise_kph, 57.0, places=2)

    # Short +1 km/h press steps cluster speed 60 -> 61 and physical target 57 -> 58
    for pressed in (True, False):
      CS = car.CarState(
        vEgo=57.0 * CV.KPH_TO_MS,
        vEgoCluster=60.0 * CV.KPH_TO_MS,
        cruiseState={"available": True},
        buttonEvents=[ButtonEvent(type=ButtonType.accelCruise, pressed=pressed)],
      )
      self.v_cruise_helper.update_v_cruise(CS, enabled=True, is_metric=True)
    assert self.v_cruise_helper.v_cruise_cluster_kph == 61.0
    self.assertAlmostEqual(self.v_cruise_helper.v_cruise_kph, 58.0, places=2)

    # Gas-override SET at 70 km/h cluster (67 km/h physical) clips cluster target to 70
    for pressed in (True, False):
      CS = car.CarState(
        vEgo=67.0 * CV.KPH_TO_MS,
        vEgoCluster=70.0 * CV.KPH_TO_MS,
        gasPressed=True,
        cruiseState={"available": True},
        buttonEvents=[ButtonEvent(type=ButtonType.decelCruise, pressed=pressed)],
      )
      self.v_cruise_helper.update_v_cruise(CS, enabled=True, is_metric=True)
    assert self.v_cruise_helper.v_cruise_cluster_kph == 70.0
    self.assertAlmostEqual(self.v_cruise_helper.v_cruise_kph, 67.0, places=2)

  def test_cluster_offset_cold_start_and_min_speed_floor(self):
    """
    Asserts engaging from standstill starts at 0 offset, seeds immediately upon passing
    18 km/h (5 m/s), and allows physical vCruise below v_cruise_min (30) when MAX is 30.
    """
    helper = VCruiseHelper(car.CarParams(pcmCruise=False), custom.CarParamsSP(pcmCruiseSpeed=False))
    CS_stop = car.CarState(vEgo=0.0, vEgoCluster=0.0, standstill=True, cruiseState={"available": True})
    helper.initialize_v_cruise(CS_stop, 60)
    assert helper.v_cruise_cluster_kph == 60.0
    assert helper.v_cruise_kph == 60.0  # unseeded at standstill

    # Passing 20 km/h (> 5 m/s) with +3 km/h cluster offset seeds immediately
    CS_moving = car.CarState(
      vEgo=20.0 * CV.KPH_TO_MS,
      vEgoCluster=23.0 * CV.KPH_TO_MS,
      standstill=False,
      cruiseState={"available": True},
    )
    helper.update_v_cruise(CS_moving, enabled=True, is_metric=True)
    assert helper.v_cruise_cluster_kph == 60.0
    self.assertAlmostEqual(helper.v_cruise_kph, 57.0, places=2)

    # Stepping down to minimum cluster set speed (30 km/h) allows physical 27.0 km/h
    helper.v_cruise_cluster_kph = 31.0
    for pressed in (True, False):
      CS = car.CarState(
        vEgo=28.0 * CV.KPH_TO_MS,
        vEgoCluster=31.0 * CV.KPH_TO_MS,
        cruiseState={"available": True},
        buttonEvents=[ButtonEvent(type=ButtonType.decelCruise, pressed=pressed)],
      )
      helper.update_v_cruise(CS, enabled=True, is_metric=True)
    assert helper.v_cruise_cluster_kph == 30.0
    self.assertAlmostEqual(helper.v_cruise_kph, 27.0, places=2)

  def test_sla_non_pcm_updates_cluster_set_speed(self):
    """
    Asserts Speed Limit Assist on non-PCM cars updates vCruiseCluster to the posted
    limit while physical vCruise is offset below it by (vEgoCluster - vEgo).
    """
    self.reset_cruise_speed_state()
    CS = car.CarState(
      vEgo=77.0 * CV.KPH_TO_MS,
      vEgoCluster=80.0 * CV.KPH_TO_MS,
      cruiseState={"available": True},
    )
    self.v_cruise_helper.initialize_v_cruise(CS, V_CRUISE_INITIAL)
    assert self.v_cruise_helper.v_cruise_cluster_kph == 80.0
    self.assertAlmostEqual(self.v_cruise_helper.v_cruise_kph, 77.0, places=2)

    lp_sp = custom.LongitudinalPlanSP.new_message()
    lp_sp.speedLimit.resolver.speedLimitValid = True
    lp_sp.speedLimit.resolver.speedLimitFinalLast = 60.0 * CV.KPH_TO_MS
    lp_sp.speedLimit.assist.state = custom.LongitudinalPlanSP.SpeedLimit.AssistState.active

    self.v_cruise_helper.update_speed_limit_assist(is_metric=True, LP_SP=lp_sp)
    self.v_cruise_helper.update_v_cruise(CS, enabled=True, is_metric=True)
    assert self.v_cruise_helper.v_cruise_cluster_kph == 60.0
    self.assertAlmostEqual(self.v_cruise_helper.v_cruise_kph, 57.0, places=2)
