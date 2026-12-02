import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication

from app import (
    MarketInspector,
    VisionWorker,
    AUTO_BUY_SCAN_INTERVAL_MS,
    PASSIVE_SCAN_INTERVAL_MS,
    market_has_uncertain_buy_candidates,
    market_has_remaining_selected_offers,
    parse_offer_cost,
    purchase_category,
    vision_intra_op_threads,
)
from input_control import WindowClickError
from market_vision import (
    MarketAnalysis,
    MarketOffer,
    TextDetection,
    analyze_image,
)


class MemorySettings:
    def __init__(self):
        self.values = {}

    def value(self, key, defaultValue=None):
        return self.values.get(key, defaultValue)

    def setValue(self, key, value):
        self.values[key] = value

    def sync(self):
        pass

    def status(self):
        from PySide6.QtCore import QSettings

        return QSettings.Status.NoError


class FakeOcr:
    def __call__(self, _):
        scale = 1.5

        def entry(text, x, y, width, height=20):
            x, y, width, height = (
                int(value * scale) for value in (x, y, width, height)
            )
            return (
                [
                    [x, y],
                    [x + width, y],
                    [x + width, y + height],
                    [x, y + height],
                ],
                text,
                0.99,
            )

        return [
            entry("Market", 23, 40, 104),
            entry("Admonitor", 309, 204, 140),
            entry("Uncommon", 399, 245, 80),
            entry("49,000", 327, 403, 65),
        ], None


class FakeCapture:
    def __init__(self):
        self.frame = np.zeros((729, 1793, 3), dtype=np.uint8)
        self.stopped = False

    def latest_frame(self):
        return self.frame.copy()

    def stop(self):
        self.stopped = True


def make_ocr(entries):
    def run(image: np.ndarray):
        _ = image
        detections = []
        for text, x, y, width, height in entries:
            x, y, width, height = (
                int(value * 1.5) for value in (x, y, width, height)
            )
            detections.append(
                (
                    [
                        [x, y],
                        [x + width, y],
                        [x + width, y + height],
                        [x, y + height],
                    ],
                    text,
                    0.99,
                )
            )
        return detections, None

    return run


class AppWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])

    def make_window(self, settings=None):
        window = MarketInspector(settings or MemorySettings())
        window.window_selector.clear()
        window.window_selector.addItem("Raid: Shadow Legends", 17)
        window.window_capture = FakeCapture()
        window.step_click_checkbox.setEnabled(True)
        window.vision_worker.ocr_engine = FakeOcr()
        window.analysis = analyze_image(window.window_capture.frame, FakeOcr())
        window.is_market_page = window.analysis.is_market_page
        return window

    def test_purchase_category_and_cost_parsers(self):
        self.assertEqual(
            purchase_category(
                MarketOffer("Ancient Shard", None, "200K", "", 0.99, (), False)
            ),
            "Ancient Shard",
        )
        self.assertEqual(
            purchase_category(
                MarketOffer("Admonitor", "Uncommon", "49,000", "", 0.99, (), False)
            ),
            "Uncommon",
        )
        self.assertEqual(parse_offer_cost("49,000"), 49_000)
        self.assertEqual(parse_offer_cost("1.5M"), 1_500_000)
        self.assertIsNone(parse_offer_cost("Purchased"))

    def test_market_completion_waits_for_uncertain_candidates(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        certain_analysis = analyze_image(
            image,
            make_ocr(
                [
                    ("Market", 23, 40, 104, 20),
                    ("Helmet", 309, 204, 140, 20),
                    ("50,000", 327, 403, 65, 20),
                ]
            ),
        )
        self.assertFalse(market_has_uncertain_buy_candidates(certain_analysis))

        uncertain_analysis = analyze_image(image, FakeOcr())
        self.assertTrue(market_has_uncertain_buy_candidates(uncertain_analysis))

    def test_purchase_options_filter_targets_and_verified_purchase_totals(self):
        window = self.make_window()
        try:
            window.purchase_option_checkboxes["Uncommon"].setChecked(False)
            self.assertIsNone(window._next_unprocessed_offer())
            window.purchase_option_checkboxes["Uncommon"].setChecked(True)
            self.assertIsNotNone(window._next_unprocessed_offer())

            offer = MarketOffer(
                "Admonitor", "Uncommon", "49,000", "VALID TARGET", 0.99,
                (300, 200, 140, 30), False
            )
            window.record_verified_purchase(offer)
            self.assertEqual(window.purchase_counts["Uncommon"], 1)
            self.assertEqual(window.total_spent, 49_000)
            self.assertEqual(window.purchase_spent_by_category["Uncommon"], 49_000)
            self.assertIn(
                "Uncommon: 1 bought, 49,000 spent",
                window.purchase_statistics_table.item(2, 0).text()
                + ": "
                + window.purchase_statistics_table.item(2, 1).text()
                + " bought, "
                + window.purchase_statistics_table.item(2, 2).text()
                + " spent",
            )
            self.assertEqual(
                window.total_spent_label.text(), "Total spent: 49,000 silver"
            )
            self.assertEqual(window.purchase_statistics_table.rowCount(), 4)
            self.assertEqual(
                window.purchase_statistics_table.verticalScrollBar().maximum(),
                0,
            )
            self.assertEqual(
                window.purchase_statistics_table.horizontalScrollBar().maximum(),
                0,
            )
            self.assertEqual(
                window.total_spent_label.styleSheet().split(";")[0],
                "font-size: 11pt",
            )
            self.assertIn("color: #103f80", window.total_spent_label.styleSheet())
            self.assertIn("font-weight: bold", window.total_spent_label.styleSheet())
            self.assertIn(
                "border-bottom",
                window.purchase_statistics_table.horizontalHeader().styleSheet(),
            )
        finally:
            window.window_capture = None
            window.close()

    def test_purchase_totals_and_category_selections_persist_across_restart(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            settings_path = Path(temporary_directory) / "settings.ini"
            settings = QSettings(
                str(settings_path), QSettings.Format.IniFormat
            )
            window = self.make_window(settings)
            offer = MarketOffer(
                "Ancient Shard", None, "200K", "VALID TARGET", 0.99,
                (300, 200, 140, 30), False
            )
            window.record_verified_purchase(offer)
            window.purchase_option_checkboxes["Common"].setChecked(False)
            window.window_capture = None
            window.close()

            restarted_window = self.make_window(
                QSettings(str(settings_path), QSettings.Format.IniFormat)
            )
            try:
                self.assertEqual(
                    restarted_window.purchase_counts["Ancient Shard"], 1
                )
                self.assertEqual(
                    restarted_window.purchase_spent_by_category["Ancient Shard"],
                    200_000,
                )
                self.assertEqual(restarted_window.total_spent, 200_000)
                self.assertFalse(
                    restarted_window.purchase_option_checkboxes[
                        "Common"
                    ].isChecked()
                )
                self.assertIn(
                    "Ancient Shard: 1 bought, 200,000 spent",
                    restarted_window.purchase_statistics_table.item(0, 0).text()
                    + ": "
                    + restarted_window.purchase_statistics_table.item(0, 1).text()
                    + " bought, "
                    + restarted_window.purchase_statistics_table.item(0, 2).text()
                    + " spent",
                )
                self.assertEqual(
                    restarted_window.total_spent_label.text(),
                    "Total spent: 200,000 silver",
                )
            finally:
                restarted_window.window_capture = None
                restarted_window.close()

    def test_no_buyable_grace_period_starts_timeout_after_five_seconds(self):
        window = self.make_window()
        window.auto_buy_active = True
        window.purchase_flow_active = True
        window.step_action_in_progress = True
        window.analysis = analyze_image(
            np.zeros((729, 1793, 3), dtype=np.uint8),
            make_ocr(
                [
                    ("Market", 23, 40, 104, 20),
                    ("Helmet", 309, 204, 140, 20),
                    ("50,000", 327, 403, 65, 20),
                ]
            ),
        )
        try:
            with patch("app.time.monotonic", return_value=100.0):
                window._execute_next_action()
            self.assertEqual(window.no_buyable_since, 100.0)
            self.assertFalse(window.waiting_for_no_buyable)

            with patch("app.time.monotonic", return_value=104.0):
                window.step_action_in_progress = True
                window._execute_next_action()
            self.assertFalse(window.waiting_for_no_buyable)

            with patch("app.time.monotonic", return_value=105.0):
                window.step_action_in_progress = True
                window._execute_next_action()
            self.assertTrue(window.waiting_for_no_buyable)
            self.assertEqual(window.timeout_deadline, 1005.0)
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_no_buyable_timeout_pauses_scanning_for_fifteen_minutes(self):
        window = self.make_window()
        try:
            window.auto_buy_active = True
            window.market_scan_timer.start()
            with patch("app.time.monotonic", return_value=100.0):
                capture = window.window_capture
                window.start_no_buyable_timeout()

            self.assertTrue(capture.stopped)
            self.assertIsNone(window.window_capture)
            self.assertFalse(window.capture_timer.isActive())
            self.assertFalse(window.market_scan_timer.isActive())
            self.assertTrue(window.refresh_countdown_timer.isActive())
            self.assertEqual(window.timeout_deadline, 1000.0)
            self.assertTrue(window.refresh_override_button.isEnabled())
            self.assertFalse(window.refresh_timer_label.isHidden())
            self.assertEqual(
                window.refresh_timer_label.text(),
                "Waiting for refresh in: 15:00",
            )
            with patch("app.time.monotonic", return_value=100.0):
                self.assertEqual(
                    window.current_state_text(),
                    "Waiting for refresh in 15:00",
                )
            with (
                patch.object(window, "stop_viewing") as stop_viewing,
                patch.object(window, "_request_analysis") as request_analysis,
            ):
                window.update_live_frame()
                window.scan_current_frame()
            stop_viewing.assert_not_called()
            request_analysis.assert_not_called()
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_preview_is_grayscale_during_refresh_pause(self):
        window = self.make_window()
        try:
            window.source_pixmap = window.pixmap_from_bgr(
                np.full((300, 500, 3), (0, 0, 255), dtype=np.uint8)
            )
            window.is_market_page = True
            window.waiting_for_no_buyable = True

            window.render_preview()

            paused_pixmap = window.preview.pixmap()
            self.assertIsNotNone(paused_pixmap)
            paused_color = paused_pixmap.toImage().pixelColor(10, 10)
            self.assertEqual(
                (paused_color.red(), paused_color.green(), paused_color.blue()),
                (paused_color.red(),) * 3,
            )

            window.waiting_for_no_buyable = False
            window.render_preview()
            active_pixmap = window.preview.pixmap()
            self.assertIsNotNone(active_pixmap)
            active_color = active_pixmap.toImage().pixelColor(10, 10)
            self.assertGreater(active_color.red(), active_color.green())
        finally:
            window.window_capture = None
            window.close()

    def test_exhausted_selected_categories_wait_for_market_refresh_timer(self):
        window = self.make_window()
        window.auto_buy_active = True
        window.purchase_flow_active = True
        window.step_action_in_progress = True
        window.analysis = MarketAnalysis(
            image_width=1793,
            image_height=729,
            detections=(),
            is_market_page=True,
            silver_balance="15.85M",
            refresh_timer="15m29s",
            offers=(),
        )
        try:
            self.assertFalse(
                market_has_remaining_selected_offers(
                    window.analysis, window.enabled_purchase_categories()
                )
            )
            with patch("app.time.monotonic", return_value=100.0):
                capture = window.window_capture
                window._execute_next_action()

            self.assertTrue(window.waiting_for_no_buyable)
            self.assertEqual(window.pause_reason, "market_refresh")
            self.assertEqual(window.timeout_deadline, 1030.0)
            self.assertTrue(capture.stopped)
            self.assertTrue(window.refresh_override_button.isEnabled())
            self.assertFalse(window.refresh_timer_label.isHidden())
            self.assertEqual(
                window.refresh_timer_label.text(),
                "Waiting for refresh in: 15:30",
            )
            with patch("app.time.monotonic", return_value=100.0):
                self.assertEqual(
                    window.current_state_text(),
                    "Waiting for refresh in 15:30",
                )
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_not_on_market_page_starts_fifteen_minute_timeout_after_grace(self):
        window = self.make_window()
        window.auto_buy_active = True
        window.purchase_flow_active = True
        window.step_action_in_progress = True
        window.analysis = MarketAnalysis(
            image_width=1793,
            image_height=729,
            detections=(),
            is_market_page=False,
            silver_balance=None,
            refresh_timer=None,
            offers=(),
        )
        try:
            with patch("app.time.monotonic", return_value=100.0):
                window._execute_next_action()
            self.assertEqual(window.no_buyable_since, 100.0)
            self.assertFalse(window.waiting_for_no_buyable)

            with patch("app.time.monotonic", return_value=115.0):
                window.step_action_in_progress = True
                capture = window.window_capture
                window._execute_next_action()

            self.assertTrue(window.waiting_for_no_buyable)
            self.assertEqual(window.pause_reason, "no_buyable")
            self.assertEqual(window.timeout_deadline, 1015.0)
            self.assertTrue(capture.stopped)
            self.assertTrue(window.refresh_override_button.isEnabled())
            self.assertEqual(
                window.refresh_timer_label.text(),
                "Waiting for refresh in: 15:00",
            )
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_unverified_target_screen_starts_fifteen_minute_timeout(self):
        window = self.make_window()
        window.auto_buy_active = True
        window.purchase_flow_active = True
        window.pending_offer = window.analysis.offers[0]
        window.pending_card_key = (0, False)
        window.analysis = MarketAnalysis(
            image_width=1793,
            image_height=729,
            detections=(),
            is_market_page=False,
            silver_balance=None,
            refresh_timer=None,
            offers=(),
        )
        try:
            with patch("app.time.monotonic", return_value=100.0):
                window.step_action_in_progress = True
                window._execute_next_action()

            self.assertEqual(window.no_buyable_since, 100.0)
            self.assertFalse(window.waiting_for_no_buyable)
            self.assertIn("5s before timeout", window.click_status_label.text())

            with patch("app.time.monotonic", return_value=105.0):
                window.step_action_in_progress = True
                capture = window.window_capture
                window._execute_next_action()

            self.assertTrue(window.waiting_for_no_buyable)
            self.assertEqual(window.pause_reason, "no_buyable")
            self.assertEqual(window.timeout_deadline, 1005.0)
            self.assertTrue(capture.stopped)
            self.assertTrue(window.refresh_override_button.isEnabled())
            self.assertEqual(
                window.refresh_timer_label.text(),
                "Waiting for refresh in: 15:00",
            )
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_refresh_button_overrides_cooldown_and_restarts_capture(self):
        window = self.make_window()
        try:
            window.auto_buy_active = True
            with patch("app.time.monotonic", return_value=100.0):
                window.start_no_buyable_timeout()
            self.assertTrue(window.refresh_override_button.isEnabled())

            def restart_capture():
                window.window_capture = FakeCapture()
                window.capture_timer.start()
                window.market_scan_timer.start()

            with patch.object(window, "start_viewing", side_effect=restart_capture):
                window.refresh_override_button.click()

            self.assertFalse(window.waiting_for_no_buyable)
            self.assertIsNone(window.timeout_deadline)
            self.assertFalse(window.refresh_countdown_timer.isActive())
            self.assertFalse(window.refresh_override_button.isEnabled())
            self.assertIsNotNone(window.window_capture)
            self.assertTrue(window.capture_timer.isActive())
            self.assertTrue(window.market_scan_timer.isActive())
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_auto_buy_advances_without_manual_controls(self):
        window = self.make_window()
        try:
            window.auto_buy_active = True
            window.purchase_flow_active = True

            with patch(
                "app.click_window_client_point", return_value=(400, 300)
            ) as send_click:
                analysis = window.analysis
                assert analysis is not None
                window.on_analysis_ready(
                    window.analysis_generation, analysis
                )

            send_click.assert_called_once()
            self.assertIsNotNone(window.pending_offer)
            self.assertFalse(window.step_click_checkbox.isChecked())
            self.assertTrue(window.purchase_flow_active)
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_auto_buy_button_is_an_on_off_toggle(self):
        window = self.make_window()
        try:
            capture = window.window_capture
            self.assertTrue(window.debug_controls.isHidden())
            controls = window.centralWidget().layout().itemAt(0).layout()
            self.assertIs(controls.itemAt(0).widget(), window.auto_buy_button)
            self.assertEqual(
                controls.itemAt(1).layout().itemAt(0).widget().text(),
                "Purchase:",
            )
            self.assertIs(controls.itemAt(2).widget(), window.total_spent_label)
            self.assertIs(
                controls.itemAt(4).widget(), window.refresh_override_button
            )
            self.assertEqual(window.refresh_override_button.text(), "refresh")
            self.assertIs(
                controls.itemAt(5).widget(), window.debug_controls_toggle
            )
            self.assertIn("#9bd8f5", window.refresh_override_button.styleSheet())
            self.assertIn("#c94c4c", window.auto_buy_button.styleSheet())
            self.assertIn("#2e9d57", window.auto_buy_button.styleSheet())
            with patch.object(window, "scan_current_frame"):
                window.auto_buy_button.setChecked(True)
                self.assertTrue(window.auto_buy_active)
                self.assertEqual(window.auto_buy_button.text(), "Auto-buy: ON")
                self.assertEqual(
                    window.market_scan_timer.interval(),
                    AUTO_BUY_SCAN_INTERVAL_MS,
                )

                window.auto_buy_button.setChecked(False)

            self.assertFalse(window.auto_buy_active)
            self.assertEqual(window.auto_buy_button.text(), "Auto-buy: OFF")
            self.assertTrue(capture.stopped)
            self.assertIsNone(window.window_capture)
            self.assertFalse(window.capture_timer.isActive())
            self.assertFalse(window.market_scan_timer.isActive())
            self.assertEqual(
                window.market_scan_timer.interval(), PASSIVE_SCAN_INTERVAL_MS
            )

            window.debug_controls_toggle.setChecked(True)
            self.assertFalse(window.debug_controls.isHidden())
            self.assertFalse(window.status.isHidden())
            self.assertFalse(window.click_status_label.isHidden())
            self.assertFalse(window.input_diagnostic_label.isHidden())
            self.assertFalse(window.target_verification_label.isHidden())
            self.assertFalse(window.persistence_status_label.isHidden())
        finally:
            window.window_capture = None
            window.close()

    def test_debug_details_are_hidden_and_state_is_compact(self):
        window = self.make_window()
        try:
            self.assertTrue(window.status.isHidden())
            self.assertTrue(window.click_status_label.isHidden())
            self.assertTrue(window.input_diagnostic_label.isHidden())
            self.assertTrue(window.target_verification_label.isHidden())
            self.assertTrue(window.persistence_status_label.isHidden())
            self.assertEqual(window.current_state_text(), "Viewing")
            window.auto_buy_active = True
            self.assertEqual(window.current_state_text(), "Scanning Market")
            window.debug_controls_toggle.setChecked(True)
            self.assertFalse(window.input_diagnostic_label.isHidden())
            self.assertFalse(window.target_verification_label.isHidden())
            self.assertFalse(window.click_status_label.isHidden())
        finally:
            window.window_capture = None
            window.close()

    def test_timeout_countdown_resumes_scanning_at_deadline(self):
        window = self.make_window()
        try:
            window.auto_buy_button.blockSignals(True)
            window.auto_buy_button.setChecked(True)
            window.auto_buy_button.blockSignals(False)
            window.auto_buy_active = True
            window.waiting_for_no_buyable = True
            window.timeout_deadline = 100.0
            window.processed_card_keys.add((2, False))
            window.window_capture = None
            window.market_scan_timer.stop()

            def restart_capture():
                window.window_capture = FakeCapture()
                window.capture_timer.start()
                window.market_scan_timer.start()

            with (
                patch("app.time.monotonic", return_value=100.0),
                patch.object(
                    window, "start_viewing", side_effect=restart_capture
                ) as start_viewing,
            ):
                window.update_timeout_countdown()

            self.assertFalse(window.waiting_for_no_buyable)
            self.assertIsNone(window.timeout_deadline)
            self.assertTrue(window.purchase_flow_active)
            self.assertTrue(window.auto_buy_button.isChecked())
            self.assertTrue(window.market_scan_timer.isActive())
            self.assertFalse(window.processed_card_keys)
            start_viewing.assert_called_once()
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_auto_buy_toggle_cancels_timeout_without_restarting_capture(self):
        window = self.make_window()
        try:
            window.auto_buy_button.blockSignals(True)
            window.auto_buy_button.setChecked(True)
            window.auto_buy_button.blockSignals(False)
            window.auto_buy_active = True
            window.waiting_for_no_buyable = True
            window.timeout_deadline = 120.0
            window.window_capture = None
            window.capture_timer.stop()
            window.market_scan_timer.stop()
            window.refresh_countdown_timer.start()

            window.auto_buy_button.setChecked(False)

            self.assertFalse(window.auto_buy_active)
            self.assertFalse(window.waiting_for_no_buyable)
            self.assertIsNone(window.timeout_deadline)
            self.assertFalse(window.refresh_countdown_timer.isActive())
            self.assertFalse(window.capture_timer.isActive())
            self.assertFalse(window.market_scan_timer.isActive())
            self.assertTrue(window.window_selector.isEnabled())
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_changing_purchase_options_during_timeout_restarts_capture(self):
        window = self.make_window()
        try:
            window.auto_buy_button.blockSignals(True)
            window.auto_buy_button.setChecked(True)
            window.auto_buy_button.blockSignals(False)
            window.auto_buy_active = True
            window.waiting_for_no_buyable = True
            window.timeout_deadline = 900.0
            window.window_capture.stop()
            window.window_capture = None

            def restart_capture():
                window.window_capture = FakeCapture()
                window.capture_timer.start()
                window.market_scan_timer.start()

            with patch.object(window, "start_viewing", side_effect=restart_capture):
                window.purchase_option_checkboxes["Common"].setChecked(False)

            self.assertFalse(window.waiting_for_no_buyable)
            self.assertIsNone(window.timeout_deadline)
            self.assertIsNotNone(window.window_capture)
            self.assertTrue(window.market_scan_timer.isActive())
        finally:
            window.stop_auto_buy()
            window.window_capture = None
            window.close()

    def test_passive_analysis_does_not_disable_step_button(self):
        window = self.make_window()
        try:
            self.assertEqual(window.capture_timer.interval(), 67)
            self.assertEqual(
                window.capture_timer.timerType(), Qt.TimerType.PreciseTimer
            )
            window.step_click_checkbox.setChecked(True)
            window.analysis_in_flight = True
            window.refresh_step_click_controls()

            self.assertTrue(window.step_button.isEnabled())
        finally:
            window.window_capture = None
            window.close()

    def test_vision_worker_caps_onnx_cpu_threads(self):
        options = []

        class FakeRapidOCR:
            def __init__(self, **kwargs):
                options.append(kwargs)

        worker = VisionWorker()
        frame = np.zeros((2, 2, 3), dtype=np.uint8)
        with (
            patch.dict(
                "sys.modules",
                {"rapidocr_onnxruntime": type("Module", (), {"RapidOCR": FakeRapidOCR})},
            ),
            patch("app.analyze_image", return_value=object()) as analyze,
        ):
            worker.analyze_frame(1, frame, "Knecht")

        self.assertEqual(
            options,
            [
                {
                    "intra_op_num_threads": vision_intra_op_threads(),
                    "inter_op_num_threads": 1,
                }
            ],
        )
        analyze.assert_called_once_with(
            frame,
            worker.ocr_engine,
            expected_confirmation_name="Knecht",
        )

    def test_vision_thread_count_scales_to_a_small_safe_limit(self):
        with patch("app.os.cpu_count", return_value=28):
            self.assertEqual(vision_intra_op_threads(), 4)
        with patch("app.os.cpu_count", return_value=4):
            self.assertEqual(vision_intra_op_threads(), 2)

    def test_step_during_scan_queues_revalidation_and_sends_one_banner_click(self):
        window = self.make_window()
        frame = np.zeros((729, 1793, 3), dtype=np.uint8)
        try:
            window.step_click_checkbox.setChecked(True)
            window.refresh_step_click_controls()
            self.assertTrue(window.step_button.isEnabled())
            self.assertTrue(window._request_analysis(frame))

            with (
                patch("app.click_window_client_point") as send_click,
                patch("app.win32gui.SetForegroundWindow") as focus_inspector,
            ):
                window.perform_next_action()
                self.assertTrue(window.step_requested_after_scan)
                self.assertFalse(window.step_button.isEnabled())

                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and send_click.call_count == 0:
                    self.application.processEvents()
                    time.sleep(0.01)

                self.assertEqual(send_click.call_count, 1)
                self.assertEqual(
                    send_click.call_args.args,
                    (17, (1793, 729), (365, 327)),
                )
                self.assertEqual(send_click.call_args.kwargs, {})
                self.assertTrue(window.step_click_checkbox.isChecked())
                self.assertTrue(window.step_click_checkbox.isEnabled())
                self.assertIsNotNone(window.pending_offer)
                self.assertTrue(window.purchase_flow_active)
                self.assertFalse(window.step_button.isEnabled())
                self.assertIn("Buying:", window.click_status_label.text())
                focus_inspector.assert_not_called()
        finally:
            window.window_capture = None
            window.close()

    def test_step_click_failure_keeps_manual_mode_armed_and_requires_fresh_scan(self):
        window = self.make_window()
        try:
            window.step_click_checkbox.setChecked(True)
            window.refresh_step_click_controls()
            window.step_action_in_progress = True

            with patch(
                "app.click_window_client_point",
                side_effect=WindowClickError("test input failure"),
            ):
                window._execute_next_action()

            self.assertTrue(window.step_click_checkbox.isChecked())
            self.assertTrue(window.step_click_checkbox.isEnabled())
            self.assertIsNone(window.analysis)
            self.assertTrue(window.step_button.isEnabled())
            self.assertIn("fresh scan is required", window.status.text())
            self.assertIn("test input failure", window.input_diagnostic_label.text())
            window.update_live_frame()
            self.assertIn("test input failure", window.input_diagnostic_label.text())
        finally:
            window.window_capture = None
            window.close()

    def test_live_preview_does_not_replace_persistent_input_diagnostic(self):
        window = self.make_window()
        try:
            window.set_input_diagnostic(
                "SendInput did not accept the target click.", error=True
            )

            window.update_live_frame()

            self.assertIn(
                "SendInput did not accept the target click.",
                window.input_diagnostic_label.text(),
            )
        finally:
            window.window_capture = None
            window.close()

    def test_next_action_recovers_by_scanning_when_analysis_is_missing(self):
        window = self.make_window()
        try:
            window.step_click_checkbox.setChecked(True)
            window.analysis = None
            window.refresh_step_click_controls()
            self.assertTrue(window.step_button.isEnabled())

            with patch("app.click_window_client_point") as send_click:
                window.perform_next_action()
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and send_click.call_count == 0:
                    self.application.processEvents()
                    time.sleep(0.01)

            send_click.assert_called_once_with(
                17, (1793, 729), (365, 327)
            )
        finally:
            window.window_capture = None
            window.close()

    def test_next_action_stays_enabled_when_current_scan_has_no_eligible_target(self):
        window = self.make_window()
        try:
            window.step_click_checkbox.setChecked(True)
            window.analysis = MarketAnalysis(
                image_width=1793,
                image_height=729,
                detections=(),
                is_market_page=False,
                silver_balance=None,
                refresh_timer=None,
                offers=(),
            )
            window.refresh_step_click_controls()

            self.assertTrue(window.step_button.isEnabled())
            self.assertIn("rescan Raid", window.click_status_label.text())
        finally:
            window.window_capture = None
            window.close()

    def test_detected_target_can_be_clicked_without_market_header(self):
        window = self.make_window()
        try:
            window.step_click_checkbox.setChecked(True)
            window.analysis = MarketAnalysis(
                image_width=window.analysis.image_width,
                image_height=window.analysis.image_height,
                detections=window.analysis.detections,
                is_market_page=False,
                silver_balance=None,
                refresh_timer=None,
                offers=window.analysis.offers,
            )
            window.is_market_page = False
            window.refresh_step_click_controls()
            self.assertTrue(window.step_button.isEnabled())
            self.assertIn("page unverified", window.click_status_label.text())

            window.step_action_in_progress = True
            with patch(
                "app.click_window_client_point", return_value=(500, 400)
            ) as send_click:
                window._execute_next_action()

            send_click.assert_called_once_with(
                17, (1793, 729), (365, 327)
            )
            self.assertIn("Mouse messages posted to Admonitor", window.status.text())
            self.assertIn(
                "Windows verified the cursor at screen point (500, 400)",
                window.input_diagnostic_label.text(),
            )
            self.assertEqual(window.pending_offer.name, "Admonitor")
            self.assertTrue(window.step_click_checkbox.isChecked())
        finally:
            window.window_capture = None
            window.close()

    def test_non_market_transition_does_not_mark_selected_target_excluded(self):
        window = self.make_window()
        try:
            window.step_click_checkbox.setChecked(True)
            window.pending_offer = window.analysis.offers[0]
            detail_offer = MarketOffer(
                name="Admonitor",
                rarity=None,
                cost=None,
                classification="EXCLUDED",
                confidence=0.99,
                bounds=(500, 140, 120, 25),
                purchased=False,
            )
            window.analysis = MarketAnalysis(
                image_width=1793,
                image_height=729,
                detections=(),
                is_market_page=False,
                silver_balance=None,
                refresh_timer=None,
                offers=(detail_offer,),
            )
            window.is_market_page = False

            window.populate_results(window.analysis)
            window.refresh_step_click_controls()
            window.update_market_summary(window.analysis)

            self.assertEqual(window.results.rowCount(), 1)
            self.assertEqual(window.results.item(0, 3).text(), "VERIFYING")
            self.assertTrue(window.step_click_checkbox.isChecked())
            self.assertTrue(window.step_button.isEnabled())
            self.assertEqual(
                window.page_label.text(), "Page: VERIFYING TARGET SCREEN"
            )
        finally:
            window.window_capture = None
            window.close()

    def test_pending_shard_confirmation_shows_only_selected_offer_over_market(self):
        window = self.make_window()
        try:
            window.pending_offer = MarketOffer(
                name="Mystery Shard",
                rarity=None,
                cost="5,000",
                classification="VALID TARGET",
                confidence=0.99,
                bounds=(300, 205, 127, 25),
                purchased=False,
            )
            window.analysis = MarketAnalysis(
                image_width=1793,
                image_height=729,
                detections=(),
                is_market_page=True,
                silver_balance="15.85M",
                refresh_timer="15m44s",
                offers=window.analysis.offers,
            )
            window.is_market_page = True

            window.populate_results(window.analysis)
            window.update_market_summary(window.analysis)

            self.assertEqual(window.results.rowCount(), 1)
            self.assertEqual(window.results.item(0, 0).text(), "Mystery Shard")
            self.assertEqual(window.results.item(0, 3).text(), "VERIFYING")
            self.assertEqual(
                window.page_label.text(), "Page: VERIFYING TARGET SCREEN"
            )
        finally:
            window.window_capture = None
            window.close()

    def test_manual_mode_can_be_cancelled_while_a_step_is_queued(self):
        window = self.make_window()
        try:
            window.step_click_checkbox.setChecked(True)
            window.refresh_step_click_controls()
            window.analysis_in_flight = True

            window.perform_next_action()

            self.assertTrue(window.step_action_in_progress)
            self.assertTrue(window.step_click_checkbox.isEnabled())
            window.step_click_checkbox.setChecked(False)
            self.assertFalse(window.step_action_in_progress)
            self.assertFalse(window.step_requested_after_scan)
            self.assertFalse(window.analysis_requested_for_step)
        finally:
            window.window_capture = None
            window.close()

    def test_passive_scan_clicks_get_only_after_matching_offer_verifies(self):
        window = self.make_window()
        offer = MarketOffer(
            "Windtalker",
            "Uncommon",
            "49,000",
            "VALID TARGET",
            0.99,
            (309, 204, 140, 30),
            False,
        )
        try:
            window.step_click_checkbox.setChecked(True)
            window.purchase_flow_active = True
            window.pending_offer = offer
            window.pending_card_key = (1, False)
            window.analysis = MarketAnalysis(
                1793,
                729,
                (
                    TextDetection(
                        "Outrider (SW-USM)",
                        0.99,
                        (800, 50, 160, 30),
                        "GREEN-LIST CHAMPION",
                    ),
                    TextDetection("Uncommon", 0.98, (1400, 150, 90, 20), "RARITY TAG"),
                    TextDetection("49,000", 0.99, (250, 640, 100, 25), "REVIEW"),
                    TextDetection("Get", 0.99, (380, 650, 50, 25), "REVIEW"),
                ),
                False,
                None,
                None,
                (),
            )

            with patch("app.click_window_client_point") as send_click:
                window.on_analysis_ready(window.analysis_generation, window.analysis)

            send_click.assert_not_called()
            self.assertTrue(window.purchase_flow_active)
            self.assertFalse(window.step_button.isEnabled())
            self.assertIn("Target not verified:", window.status.text())
            self.assertIn("champion name Windtalker", window.status.text())
            self.assertIn(
                "champion name Windtalker",
                window.target_verification_label.text(),
            )
        finally:
            window.window_capture = None
            window.close()

    def test_purchase_flow_confirms_same_card_before_readying_next_target(self):
        window = self.make_window()
        market_analysis = window.analysis
        assert market_analysis is not None
        market_offer = market_analysis.offers[0]
        card_key = (0, False)
        modal = MarketAnalysis(
            1793,
            729,
            (
                TextDetection(
                    "Admonitor (SW-USM)",
                    0.99,
                    (800, 50, 160, 30),
                    "GREEN-LIST CHAMPION",
                ),
                TextDetection("Uncommon", 0.98, (1400, 150, 90, 20), "RARITY TAG"),
                TextDetection("49,000", 0.99, (250, 640, 100, 25), "REVIEW"),
                TextDetection("Get", 0.99, (380, 650, 50, 25), "REVIEW"),
            ),
            False,
            None,
            None,
            (),
        )
        try:
            window.step_click_checkbox.setChecked(True)
            window.purchase_flow_active = True
            window.pending_offer = market_offer
            window.pending_card_key = card_key
            window.analysis = modal

            with (
                patch("app.click_window_client_point") as send_click,
                patch.object(window, "_request_fresh_step_analysis") as fresh_scan,
            ):
                window.on_analysis_ready(window.analysis_generation, modal)
                fresh_scan.assert_called_once_with()
                send_click.assert_not_called()

                window.analysis_requested_for_step = True
                window.step_action_in_progress = True
                window.on_analysis_ready(window.analysis_generation, modal)

            send_click.assert_called_once_with(17, (1793, 729), (405, 662))
            self.assertTrue(window.awaiting_market_return)
            self.assertTrue(window.purchase_flow_active)
            self.assertEqual(window.processed_card_keys, set())
            self.assertIn(
                "No champion-close click has been sent yet",
                window.input_diagnostic_label.text(),
            )

            purchased_detections = tuple(
                TextDetection(
                    "Purchased"
                    if detection.text == "49,000"
                    else detection.text,
                    detection.confidence,
                    detection.bounds,
                    detection.classification,
                )
                for detection in market_analysis.detections
            )
            purchased_offer = MarketOffer(
                market_offer.name,
                market_offer.rarity,
                None,
                "EXCLUDED",
                market_offer.confidence,
                market_offer.bounds,
                True,
            )
            purchased_analysis = MarketAnalysis(
                1793,
                729,
                purchased_detections,
                True,
                "15.85M",
                "15m44s",
                (purchased_offer,),
            )
            with patch("app.click_window_client_point") as send_click:
                window.on_analysis_ready(
                    window.analysis_generation, purchased_analysis
                )

            send_click.assert_not_called()
            self.assertFalse(window.purchase_flow_active)
            self.assertFalse(window.awaiting_market_return)
            self.assertEqual(window.processed_card_keys, {card_key})
            self.assertEqual(window.purchase_counts["Uncommon"], 1)
            self.assertEqual(window.total_spent, 49_000)
            self.assertTrue(window.step_button.isEnabled())
            self.assertIn("Purchase verified", window.status.text())
        finally:
            window.window_capture = None
            window.close()

    def test_purchase_flow_waits_safely_when_market_has_not_marked_purchased(self):
        window = self.make_window()
        analysis = window.analysis
        assert analysis is not None
        try:
            window.step_click_checkbox.setChecked(True)
            window.purchase_flow_active = True
            window.awaiting_market_return = True
            window.champion_close_attempt_count = 1
            window.last_get_offer = analysis.offers[0]
            window.last_get_card_key = (0, False)

            with patch("app.click_window_client_point") as send_click:
                window.on_analysis_ready(window.analysis_generation, analysis)

            send_click.assert_not_called()
            self.assertTrue(window.purchase_flow_active)
            self.assertTrue(window.awaiting_market_return)
            self.assertEqual(window.processed_card_keys, set())
            self.assertFalse(window.step_button.isEnabled())
            self.assertIn(
                "champion title was not uniquely verified", window.status.text()
            )
            self.assertIn(
                "Champion close not verified",
                window.target_verification_label.text(),
            )
            self.assertIn(
                "Champion close click not sent",
                window.input_diagnostic_label.text(),
            )
            self.assertEqual(
                window.page_label.text(), "Page: CHAMPION CLOSE NOT VERIFIED"
            )
        finally:
            window.window_capture = None
            window.close()

    def test_purchase_flow_clicks_verified_champion_close_before_market_check(self):
        window = self.make_window()
        analysis = MarketAnalysis(
            1792,
            700,
            (
                TextDetection(
                    "Knecht Lvl.1",
                    0.944,
                    (685, 12, 178, 25),
                    "GREEN-LIST CHAMPION",
                ),
                TextDetection("X", 0.752, (1733, 14, 22, 20), "REVIEW"),
            ),
            False,
            None,
            None,
            (),
        )
        offer = MarketOffer(
            "Knecht", "Common", "10,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        try:
            window.step_click_checkbox.setChecked(True)
            window.purchase_flow_active = True
            window.awaiting_market_return = True
            window.last_get_offer = offer
            window.last_get_card_key = (0, False)
            window.analysis = analysis

            with (
                patch("app.click_window_client_point") as send_click,
                patch.object(window, "_request_fresh_step_analysis") as fresh_scan,
            ):
                window.on_analysis_ready(window.analysis_generation, analysis)
                fresh_scan.assert_called_once_with()
                send_click.assert_not_called()

                window.analysis_requested_for_step = True
                window.step_action_in_progress = True
                window.on_analysis_ready(window.analysis_generation, analysis)

            send_click.assert_called_once_with(
                17,
                (1792, 700),
                (1744, 24),
                allow_top_header=True,
                physical_mouse=True,
            )
            self.assertEqual(window.champion_close_attempt_count, 1)
            self.assertTrue(window.awaiting_market_return)
            self.assertTrue(window.purchase_flow_active)

            with (
                patch("app.click_window_client_point") as retry_click,
                patch.object(window, "_request_fresh_step_analysis") as fresh_scan,
            ):
                window.on_analysis_ready(window.analysis_generation, analysis)
                fresh_scan.assert_called_once_with()
                retry_click.assert_not_called()

                window.analysis_requested_for_step = True
                window.step_action_in_progress = True
                window.on_analysis_ready(window.analysis_generation, analysis)

            retry_click.assert_called_once_with(
                17,
                (1792, 700),
                (1744, 24),
                allow_top_header=True,
                physical_mouse=True,
            )
            self.assertEqual(window.champion_close_attempt_count, 2)
            self.assertIn("close click #2", window.status.text())
        finally:
            window.window_capture = None
            window.close()

    def test_purchase_flow_will_not_click_get_without_selected_card_identity(self):
        window = self.make_window()
        analysis = window.analysis
        assert analysis is not None
        try:
            window.step_click_checkbox.setChecked(True)
            window.purchase_flow_active = True
            window.step_action_in_progress = True
            window.pending_offer = analysis.offers[0]
            window.pending_card_key = None
            window.analysis = MarketAnalysis(
                1793, 729, (), False, None, None, ()
            )

            with patch("app.click_window_client_point") as send_click:
                window._execute_next_action()

            send_click.assert_not_called()
            self.assertFalse(window.purchase_flow_active)
            self.assertIn("card identity is unavailable", window.status.text())
        finally:
            window.window_capture = None
            window.close()

    def test_unchecking_supervised_buying_cancels_the_purchase_flow(self):
        window = self.make_window()
        analysis = window.analysis
        assert analysis is not None
        try:
            window.step_click_checkbox.setChecked(True)
            window.purchase_flow_active = True
            window.pending_offer = analysis.offers[0]
            window.pending_card_key = (0, False)

            window.step_click_checkbox.setChecked(False)

            self.assertFalse(window.purchase_flow_active)
            self.assertIsNone(window.pending_offer)
            self.assertIsNone(window.pending_card_key)
            self.assertFalse(window.awaiting_market_return)
        finally:
            window.window_capture = None
            window.close()

    def test_ocr_failure_stops_the_purchase_flow_without_more_clicks(self):
        window = self.make_window()
        analysis = window.analysis
        assert analysis is not None
        try:
            window.step_click_checkbox.setChecked(True)
            window.purchase_flow_active = True
            window.pending_offer = analysis.offers[0]
            window.pending_card_key = (0, False)

            window.on_analysis_failed(
                window.analysis_generation, "test OCR failure"
            )

            self.assertFalse(window.purchase_flow_active)
            self.assertFalse(window.step_action_in_progress)
            self.assertIsNone(window.analysis)
            self.assertIn("test OCR failure", window.status.text())
        finally:
            window.window_capture = None
            window.close()


if __name__ == "__main__":
    unittest.main()
