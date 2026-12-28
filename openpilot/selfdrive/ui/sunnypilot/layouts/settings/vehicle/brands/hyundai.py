"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands.base import BrandSettings
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.widgets import DialogResult
from openpilot.system.ui.widgets.confirm_dialog import ConfirmDialog
from openpilot.system.ui.sunnypilot.widgets.list_view import multiple_button_item_sp, toggle_item_sp
from opendbc.car.hyundai.values import CAR, UNSUPPORTED_LONGITUDINAL_CAR
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

CAMERA_SCC_LKAS12_FLAG = getattr(HyundaiFlagsSP, "CAMERA_SCC_LKAS12", 1 << 12)

ONROAD_ONLY_DESCRIPTION = tr_noop("Start the vehicle to check vehicle compatibility.")
PLATFORM_UNAVAILABLE = tr_noop("This feature is currently not available on this platform.")

DESCRIPTIONS = {
  "mute_isla_chimes": tr_noop(
    "Mute Intelligent Speed Limit Assist (ISLA) overspeed chimes and speed-limit change tones " +
    "while keeping cluster speed-limit sign recognition active."
  ),
  "suppress_daw_warnings": tr_noop(
    "Suppress camera-based Driver Attention Warning (DAW) swaying alerts and chimes " +
    "while preserving Forward Collision Warning (FCW) and AEB chimes."
  ),
}


class HyundaiSettings(BrandSettings):
  def __init__(self):
    super().__init__()
    self.alpha_long_available = False
    self._available: dict[str, bool] = {}

    tuning_texts = [tr("Off"), tr("Dynamic"), tr("Predictive")]
    self.longitudinal_tuning_item = multiple_button_item_sp(tr("Custom Longitudinal Tuning"), "", tuning_texts,
                                                            button_width=300, callback=self._on_tuning_selected,
                                                            param="HyundaiLongitudinalTuning", inline=False)

    self.mute_isla_chimes = toggle_item_sp(
      lambda: tr("Mute ISLA Speed Limit Chimes"),
      description=lambda: tr(DESCRIPTIONS["mute_isla_chimes"]),
      initial_state=ui_state.params.get_bool("HyundaiMuteIslaChimes"),
      callback=self._on_enable_mute_isla_chimes,
      enabled=lambda: not ui_state.engaged,
    )

    self.suppress_daw_warnings = toggle_item_sp(
      lambda: tr("Suppress Driver Attention Warnings (DAW)"),
      description=lambda: tr(DESCRIPTIONS["suppress_daw_warnings"]),
      initial_state=ui_state.params.get_bool("HyundaiSuppressDawWarnings"),
      callback=self._on_enable_suppress_daw_warnings,
      enabled=lambda: not ui_state.engaged,
    )

    self.items = [
      self.longitudinal_tuning_item,
      self.mute_isla_chimes,
      self.suppress_daw_warnings,
    ]

  @staticmethod
  def _on_tuning_selected(index):
    ui_state.params.put("HyundaiLongitudinalTuning", index)

  def _on_toggle_with_cycle(self, item, key: str, state: bool) -> None:
    if state:
      def confirm_callback(result: int):
        if result == DialogResult.CONFIRM:
          ui_state.params.put_bool(key, True)
          ui_state.params.put_bool("OnroadCycleRequested", True)
        else:
          item.action_item.set_state(False)

      content = f"<h1>{item.title}</h1><br><p>{item.description}</p>"
      dlg = ConfirmDialog(content, tr("Enable"), rich=True, callback=confirm_callback)
      gui_app.push_widget(dlg)
    else:
      ui_state.params.put_bool(key, False)
      ui_state.params.put_bool("OnroadCycleRequested", True)

  def _on_enable_mute_isla_chimes(self, state: bool) -> None:
    self._on_toggle_with_cycle(self.mute_isla_chimes, "HyundaiMuteIslaChimes", state)

  def _on_enable_suppress_daw_warnings(self, state: bool) -> None:
    self._on_toggle_with_cycle(self.suppress_daw_warnings, "HyundaiSuppressDawWarnings", state)

  def _sync_state(self, item, key: str, available: bool) -> None:
    if not available:
      item.action_item.set_state(False)
    elif not self._available.get(key, True):
      item.action_item.set_state(ui_state.params.get_bool(key))
    self._available[key] = available

  def update_settings(self):
    self.alpha_long_available = False
    bundle = ui_state.params.get("CarPlatformBundle")
    if bundle:
      platform = bundle.get("platform")
      self.alpha_long_available = CAR[platform] not in set().union(*UNSUPPORTED_LONGITUDINAL_CAR.values())
    elif ui_state.CP is not None:
      self.alpha_long_available = ui_state.CP.alphaLongitudinalAvailable

    tuning_param = int(ui_state.params.get("HyundaiLongitudinalTuning") or "0")
    long_enabled = ui_state.has_longitudinal_control

    long_tuning_descs = [
      tr("Your vehicle will use the Default longitudinal tuning."),
      tr("Your vehicle will use the Dynamic longitudinal tuning."),
      tr("Your vehicle will use the Predictive longitudinal tuning."),
    ]
    long_tuning_desc = long_tuning_descs[tuning_param] if tuning_param < len(long_tuning_descs) else long_tuning_descs[0]

    longitudinal_tuning_disabled = not ui_state.is_offroad() or not long_enabled
    if longitudinal_tuning_disabled:
      if not ui_state.is_offroad():
        long_tuning_desc = tr("This feature is unavailable while the car is onroad.")
      elif not long_enabled:
        long_tuning_desc = tr("This feature is unavailable because sunnypilot Longitudinal Control (Alpha) is not enabled.")

    self.longitudinal_tuning_item.action_item.set_enabled(not longitudinal_tuning_disabled)
    self.longitudinal_tuning_item.set_description(long_tuning_desc)
    self.longitudinal_tuning_item.show_description(True)
    self.longitudinal_tuning_item.action_item.set_selected_button(tuning_param)
    self.longitudinal_tuning_item.set_visible(self.alpha_long_available)

    toggles = (
      (self.mute_isla_chimes, "HyundaiMuteIslaChimes", "mute_isla_chimes"),
      (self.suppress_daw_warnings, "HyundaiSuppressDawWarnings", "suppress_daw_warnings"),
    )
    if ui_state.CP is not None and ui_state.CP_SP is not None:
      isla_daw_available = bool(ui_state.CP_SP.flags & CAMERA_SCC_LKAS12_FLAG)
      for item, key, desc_key in toggles:
        item.action_item.set_enabled(isla_daw_available and not ui_state.engaged)
        self._sync_state(item, key, isla_daw_available)
        desc = tr(DESCRIPTIONS[desc_key])
        if not isla_daw_available:
          desc = "<b>" + tr(PLATFORM_UNAVAILABLE) + "</b>\n\n" + desc
        if item.description != desc:
          item.set_description(desc)
          if not isla_daw_available:
            item.show_description(True)
    else:
      for item, _, desc_key in toggles:
        item.action_item.set_enabled(False)
        desc = "<b>" + tr(ONROAD_ONLY_DESCRIPTION) + "</b>\n\n" + tr(DESCRIPTIONS[desc_key])
        if item.description != desc:
          item.set_description(desc)
          item.show_description(True)
