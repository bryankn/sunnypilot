import pytest
import itertools
import numpy as np

from openpilot.common.parameterized import parameterized_class
from cereal import log
from openpilot.selfdrive.car.cruise import VCruiseHelper, V_CRUISE_MIN, V_CRUISE_MAX, V_CRUISE_INITIAL, V_CRUISE_UNSET, IMPERIAL_INCREMENT
from cereal import car, custom
from openpilot.common.constants import CV
from openpilot.selfdrive.test.longitudinal_maneuvers.maneuver import Maneuver

ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type


def run_cruise_simulation(cruise, e2e, personality, t_end=20.):
  man = Maneuver(
    '',
    duration=t_end,
    initial_speed=max(cruise - 1., 0.0),
    lead_relevancy=True,
    initial_distance_lead=100,
    cruise_values=[cruise],
    prob_lead_values=[0.0],
    breakpoints=[0.],
    e2e=e2e,
    personality=personality,
  )
  valid, output = man.evaluate()
  assert valid
  return output[-1, 3]


@parameterized_class(("e2e", "personality", "speed"), itertools.product(
                      [True, False], # e2e
                      log.LongitudinalPersonality.schema.enumerants, # personality
                      [5,35])) # speed
class TestCruiseSpeed:
  def test_cruise_speed(self):
    print(f'Testing {self.speed} m/s')
    cruise_speed = float(self.speed)

    simulation_steady_state = run_cruise_simulation(cruise_speed, self.e2e, self.personality)
    assert simulation_steady_state == pytest.approx(cruise_speed, abs=.01), f'Did not reach {self.speed} m/s'


# pcmCruise is covered by TestVCruiseHelperPCM and TestVCruiseHelperPCMNoCruiseSpeed below
@parameterized_class(('pcm_cruise', 'pcm_cruise_speed'), [(False, True)])
class TestVCruiseHelper:
  def setup_method(self):
    self.CP = car.CarParams(pcmCruise=self.pcm_cruise)
    self.CP_SP = custom.CarParamsSP(pcmCruiseSpeed=self.pcm_cruise_speed)
    self.v_cruise_helper = VCruiseHelper(self.CP, self.CP_SP)
    self.reset_cruise_speed_state()

  def reset_cruise_speed_state(self):
    # Two resets previous cruise speed
    for _ in range(2):
      self.v_cruise_helper.update_v_cruise(car.CarState(cruiseState={"available": False}), enabled=False, is_metric=False)

  def enable(self, v_ego, experimental_mode, dynamic_experimental_control):
    # Simulates user pressing set with a current speed
    self.v_cruise_helper.initialize_v_cruise(car.CarState(vEgo=v_ego), experimental_mode, dynamic_experimental_control)

  def test_adjust_speed(self):
    """
    Asserts speed changes on falling edges of buttons.
    """

    self.enable(V_CRUISE_INITIAL * CV.KPH_TO_MS, False, False)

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
        self.enable(V_CRUISE_INITIAL * CV.KPH_TO_MS, False, False)

      # Expected diff on enabling. Speed should not change on falling edge of pressed
      assert (not pressed) == (self.v_cruise_helper.v_cruise_kph == self.v_cruise_helper.v_cruise_kph_last)

  def test_resume_in_standstill(self):
    """
    Asserts we don't increment set speed if user presses resume/accel to exit cruise standstill.
    """

    self.enable(0, False, False)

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
      self.enable(V_CRUISE_INITIAL * CV.KPH_TO_MS, False, False)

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

    for experimental_mode in (True, False):
      for dynamic_experimental_control in (True, False):
        for v_ego in np.linspace(0, 100, 101):
          self.reset_cruise_speed_state()
          assert not self.v_cruise_helper.v_cruise_initialized

          self.enable(float(v_ego), experimental_mode, dynamic_experimental_control)
          assert V_CRUISE_INITIAL <= self.v_cruise_helper.v_cruise_kph <= V_CRUISE_MAX
          assert self.v_cruise_helper.v_cruise_initialized


class VCruiseHelperPCMBase:
  """
  Shared setup and checks for cars where the PCM handles cruise (pcmCruise=True).
  """
  pcm_cruise_speed: bool

  def setup_method(self):
    self.CP = car.CarParams(pcmCruise=True)
    self.CP_SP = custom.CarParamsSP(pcmCruiseSpeed=self.pcm_cruise_speed)
    self.v_cruise_helper = VCruiseHelper(self.CP, self.CP_SP)

  def update(self, enabled, speed=0., speed_cluster=None, available=True, button=None, pressed=False):
    cruise_state = {"available": available, "speed": speed, "speedCluster": speed if speed_cluster is None else speed_cluster}
    CS = car.CarState(cruiseState=cruise_state)
    if button is not None:
      CS.buttonEvents = [ButtonEvent(type=button, pressed=pressed)]
    self.v_cruise_helper.update_v_cruise(CS, enabled=enabled, is_metric=True)

  def test_follows_pcm_speed(self):
    """
    Asserts the set speed and cluster set speed mirror the PCM while not enabled.
    """
    for speed in np.linspace(5, 40, 36):
      self.update(enabled=False, speed=float(speed), speed_cluster=float(speed) + 1.)
      assert self.v_cruise_helper.v_cruise_kph == pytest.approx(speed * CV.MS_TO_KPH, abs=1e-3)
      assert self.v_cruise_helper.v_cruise_cluster_kph == pytest.approx((speed + 1.) * CV.MS_TO_KPH, abs=1e-3)
      assert self.v_cruise_helper.v_cruise_initialized

  def test_pcm_speed_unset(self):
    """
    Asserts a PCM speed of 0 is treated as unset, and -1 is passed through.
    """
    self.update(enabled=False, speed=20.)
    assert self.v_cruise_helper.v_cruise_initialized

    self.update(enabled=False, speed=0.)
    assert self.v_cruise_helper.v_cruise_kph == V_CRUISE_UNSET
    assert self.v_cruise_helper.v_cruise_cluster_kph == V_CRUISE_UNSET
    assert not self.v_cruise_helper.v_cruise_initialized

    self.update(enabled=False, speed=-1.)
    assert self.v_cruise_helper.v_cruise_kph == -1
    assert self.v_cruise_helper.v_cruise_cluster_kph == -1

  def test_cruise_unavailable(self):
    """
    Asserts the set speed is reset when cruise is not available.
    """
    for enabled in (False, True):
      self.update(enabled=enabled, speed=20.)
      assert self.v_cruise_helper.v_cruise_initialized

      self.update(enabled=enabled, speed=20., available=False)
      assert self.v_cruise_helper.v_cruise_kph == V_CRUISE_UNSET
      assert self.v_cruise_helper.v_cruise_cluster_kph == V_CRUISE_UNSET

  def test_initialize_v_cruise(self):
    """
    Asserts initializing the set speed is left to the PCM.
    """
    for experimental_mode in (True, False):
      self.v_cruise_helper.initialize_v_cruise(car.CarState(vEgo=20.), experimental_mode, False)
      assert not self.v_cruise_helper.v_cruise_initialized

    self.update(enabled=False, speed=20.)
    v_cruise_kph = self.v_cruise_helper.v_cruise_kph
    self.v_cruise_helper.initialize_v_cruise(car.CarState(vEgo=30.), False, False)
    assert self.v_cruise_helper.v_cruise_kph == v_cruise_kph


class TestVCruiseHelperPCM(VCruiseHelperPCMBase):
  """
  pcmCruise and pcmCruiseSpeed: the PCM always owns the set speed.
  """
  pcm_cruise_speed = True

  def test_buttons_ignored(self):
    """
    Asserts cruise buttons never adjust the set speed, including on long presses.
    """
    for btn in (ButtonType.accelCruise, ButtonType.decelCruise):
      self.update(enabled=True, speed=20., button=btn, pressed=True)
      for _ in range(100):
        self.update(enabled=True, speed=20.)
        assert self.v_cruise_helper.button_timers[btn] == 0
      self.update(enabled=True, speed=20., button=btn, pressed=False)

      assert self.v_cruise_helper.v_cruise_kph == pytest.approx(20. * CV.MS_TO_KPH, abs=1e-3)

  def test_follows_pcm_speed_enabled(self):
    """
    Asserts the set speed keeps mirroring the PCM while enabled.
    """
    for speed in (20., 25., 15.):
      self.update(enabled=True, speed=speed)
      assert self.v_cruise_helper.v_cruise_kph == pytest.approx(speed * CV.MS_TO_KPH, abs=1e-3)


class TestVCruiseHelperPCMNoCruiseSpeed(VCruiseHelperPCMBase):
  """
  pcmCruise without pcmCruiseSpeed: the PCM handles engagement,
  but we keep our own set speed while enabled.
  """
  pcm_cruise_speed = False

  def enable(self, speed):
    # the PCM speed is used as the initial set speed, own logic takes over one frame after enabling
    self.update(enabled=False, speed=speed)
    self.update(enabled=True, speed=speed)
    assert self.v_cruise_helper.v_cruise_kph == pytest.approx(speed * CV.MS_TO_KPH, abs=1e-3)

  def press(self, btn, speed):
    for pressed in (True, False):
      self.update(enabled=True, speed=speed, button=btn, pressed=pressed)

  def test_own_set_speed_when_enabled(self):
    """
    Asserts changes in PCM speed are ignored while enabled, and picked up again after disabling.
    """
    self.enable(20.)
    v_cruise_kph = self.v_cruise_helper.v_cruise_kph

    for speed in (25., 15., 0.):
      self.update(enabled=True, speed=speed)
      assert self.v_cruise_helper.v_cruise_kph == v_cruise_kph
      assert self.v_cruise_helper.v_cruise_cluster_kph == v_cruise_kph

    self.update(enabled=False, speed=25.)
    assert self.v_cruise_helper.v_cruise_kph == pytest.approx(25. * CV.MS_TO_KPH, abs=1e-3)

  def test_adjust_speed(self):
    """
    Asserts speed changes on falling edges of buttons while enabled.
    """
    self.enable(20.)

    for btn, delta in ((ButtonType.accelCruise, 1), (ButtonType.decelCruise, -1)):
      v_cruise_kph = self.v_cruise_helper.v_cruise_kph

      self.update(enabled=True, speed=20., button=btn, pressed=True)
      assert self.v_cruise_helper.v_cruise_kph == v_cruise_kph

      self.update(enabled=True, speed=20., button=btn, pressed=False)
      assert self.v_cruise_helper.v_cruise_kph == pytest.approx(v_cruise_kph + delta, abs=0.1)
      assert self.v_cruise_helper.v_cruise_cluster_kph == self.v_cruise_helper.v_cruise_kph

  def test_buttons_ignored_when_disabled(self):
    """
    Asserts cruise buttons don't adjust the set speed while not enabled.
    """
    self.update(enabled=False, speed=20.)
    for btn in (ButtonType.accelCruise, ButtonType.decelCruise):
      for pressed in (True, False):
        self.update(enabled=False, speed=20., button=btn, pressed=pressed)
        assert self.v_cruise_helper.v_cruise_kph == pytest.approx(20. * CV.MS_TO_KPH, abs=1e-3)

  def test_enable_with_button_held(self):
    """
    Asserts the button used to engage doesn't also adjust the set speed,
    own set speed logic only starts once all buttons are released.
    """
    for btn in (ButtonType.accelCruise, ButtonType.decelCruise):
      self.update(enabled=False, speed=20.)

      # engage on rising edge, PCM speed is followed while the button is held
      self.update(enabled=True, speed=20., button=btn, pressed=True)
      for speed in (21., 22.):
        self.update(enabled=True, speed=speed)
        assert self.v_cruise_helper.v_cruise_kph == pytest.approx(speed * CV.MS_TO_KPH, abs=1e-3)

      self.update(enabled=True, speed=22., button=btn, pressed=False)
      assert self.v_cruise_helper.v_cruise_kph == pytest.approx(22. * CV.MS_TO_KPH, abs=1e-3)

      # own set speed from here on
      self.update(enabled=True, speed=30.)
      assert self.v_cruise_helper.v_cruise_kph == pytest.approx(22. * CV.MS_TO_KPH, abs=1e-3)

      self.update(enabled=False, speed=20.)

  def test_minimum_set_speed(self):
    """
    Asserts the set speed can't be lowered below the minimum set speed.
    """
    self.enable(10.)
    for _ in range(20):
      self.press(ButtonType.decelCruise, 10.)

    assert self.v_cruise_helper.v_cruise_kph == self.v_cruise_helper.v_cruise_min
    assert self.v_cruise_helper.v_cruise_min > V_CRUISE_MIN
