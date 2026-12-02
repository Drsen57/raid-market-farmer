from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
import win32gui
from PySide6.QtCore import QObject, QRect, QSettings, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from elevation import is_admin, launch_elevated, show_elevation_error
from input_control import WindowClickError, click_window_client_point
from market_vision import (
    MarketAnalysis,
    MarketOffer,
    analyze_image,
    offer_card_banner_bounds,
    market_offer_is_purchased,
    offer_card_click_point,
    offer_card_position,
    offer_has_confident_market_evidence,
    offer_has_confident_cost_evidence,
    offer_has_confident_rarity_evidence,
    verified_get_button,
    verify_get_button,
    verify_champion_detail_screen,
)
from screen_capture import (
    CAPTURE_FPS,
    WindowCapture,
    list_visible_windows,
    preferred_window_handle,
)

NO_BUYABLE_GRACE_SECONDS = 5
NO_BUYABLE_PAUSE_SECONDS = 15 * 60
MARKET_REFRESH_GRACE_SECONDS = 1
PASSIVE_SCAN_INTERVAL_MS = 1_000
AUTO_BUY_SCAN_INTERVAL_MS = 250
PURCHASE_CATEGORIES = (
    "Ancient Shard",
    "Mystery Shard",
    "Uncommon",
    "Common",
)
APP_VERSION = "1.0.0"


def vision_intra_op_threads() -> int:
    return min(4, max(2, (os.cpu_count() or 8) // 4))


class TrackerSettings(Protocol):
    def value(self, key: str, defaultValue: object = None) -> object: ...

    def setValue(self, key: str, value: object) -> None: ...

    def sync(self) -> None: ...

    def status(self) -> QSettings.Status: ...


class PurchaseStatisticsTable(QTableWidget):
    def wheelEvent(self, event) -> None:
        event.accept()


def refresh_seconds(timer_text: str | None) -> int | None:
    if timer_text is None:
        return None
    match = re.fullmatch(
        r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?",
        re.sub(r"\s+", "", timer_text.casefold()),
    )
    if match is None or not any(match.groups()):
        return None
    hours, minutes, seconds = (int(value or 0) for value in match.groups())
    return hours * 3600 + minutes * 60 + seconds


def purchase_category(offer: MarketOffer) -> str | None:
    normalized_name = re.sub(r"[^a-z0-9]", "", offer.name.casefold())
    if normalized_name == "ancientshard":
        return "Ancient Shard"
    if normalized_name == "mysteryshard":
        return "Mystery Shard"
    if offer.rarity in {"Common", "Uncommon"}:
        return offer.rarity
    return None


def parse_offer_cost(cost: str) -> int | None:
    match = re.fullmatch(r"([\d,]+(?:\.\d+)?)\s*([KM]?)", cost.strip(), re.I)
    if match is None:
        return None
    try:
        amount = Decimal(match.group(1).replace(",", ""))
    except InvalidOperation:
        return None
    multiplier = {"": 1, "K": 1_000, "M": 1_000_000}[
        match.group(2).upper()
    ]
    return int(amount * multiplier)


def market_has_uncertain_buy_candidates(
    analysis: MarketAnalysis,
    enabled_categories: set[str] | None = None,
) -> bool:
    if not analysis.is_market_page:
        return True

    for offer in analysis.offers:
        normalized_name = re.sub(r"[^a-z0-9]", "", offer.name.casefold())
        is_shard = normalized_name in {"mysteryshard", "ancientshard"}
        title = next(
            (
                detection
                for detection in analysis.detections
                if detection.bounds == offer.bounds
            ),
            None,
        )
        is_champion = (
            title is not None
            and title.classification == "GREEN-LIST CHAMPION"
        )
        if not is_shard and not is_champion:
            continue
        category = purchase_category(offer)
        if enabled_categories is not None:
            if category is not None and category not in enabled_categories:
                continue
            if category is None and not (
                is_champion
                and offer.rarity is None
                and enabled_categories.intersection({"Common", "Uncommon"})
            ):
                continue
        card_key = offer_card_position(
            offer, analysis.image_width, analysis.image_height
        )
        if market_offer_is_purchased(analysis, offer, card_key):
            continue
        if title is None or title.confidence < 0.80:
            return True

        if is_champion:
            if offer.rarity is None or not offer_has_confident_rarity_evidence(
                analysis, offer
            ):
                return True
            if offer.rarity not in {"Common", "Uncommon"}:
                continue

        if (
            offer.cost is None
            or not offer_has_confident_cost_evidence(analysis, offer)
        ):
            return True
        if offer.classification == "VALID TARGET":
            return True

    return False


def market_has_remaining_selected_offers(
    analysis: MarketAnalysis, enabled_categories: set[str]
) -> bool:
    for offer in analysis.offers:
        if purchase_category(offer) not in enabled_categories:
            continue
        card_key = offer_card_position(
            offer, analysis.image_width, analysis.image_height
        )
        if not market_offer_is_purchased(analysis, offer, card_key):
            return True
    return False


class VisionWorker(QObject):
    analysis_ready = Signal(int, object)
    analysis_failed = Signal(int, str)

    def __init__(self) -> None:
        super().__init__()
        self.ocr_engine = None

    @Slot(int, object, object)
    def analyze_frame(
        self,
        generation: int,
        frame: np.ndarray,
        expected_confirmation_name: str | None = None,
    ) -> None:
        try:
            if self.ocr_engine is None:
                from rapidocr_onnxruntime import RapidOCR

                self.ocr_engine = RapidOCR(
                    intra_op_num_threads=vision_intra_op_threads(),
                    inter_op_num_threads=1,
                )
            analysis = analyze_image(
                frame,
                self.ocr_engine,
                expected_confirmation_name=expected_confirmation_name,
            )
        except (ImportError, OSError, RuntimeError, ValueError) as error:
            self.analysis_failed.emit(generation, str(error))
            return
        self.analysis_ready.emit(generation, analysis)


class MarketInspector(QMainWindow):
    analysis_requested = Signal(int, object, object)

    def __init__(self, settings: TrackerSettings | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"Raid Market Inspector {APP_VERSION}")
        self.resize(1100, 720)

        self.settings = settings or QSettings(
            "RaidMarketFarmer", "MarketFarmer"
        )
        self.persistence_warning: str | None = None
        self.image_path: Path | None = None
        self.analysis: MarketAnalysis | None = None
        self.source_pixmap: QPixmap | None = None
        self.current_frame: np.ndarray | None = None
        self.window_capture: WindowCapture | None = None
        self.analysis_in_flight = False
        self.analysis_requested_for_step = False
        self.step_requested_after_scan = False
        self.analysis_generation = 0
        self.is_market_page: bool | None = None
        self.pending_offer: MarketOffer | None = None
        self.pending_card_key: tuple[int, bool] | None = None
        self.processed_card_keys: set[tuple[int, bool]] = set()
        self.last_get_offer: MarketOffer | None = None
        self.last_get_card_key: tuple[int, bool] | None = None
        self.awaiting_market_return = False
        self.champion_close_attempt_count = 0
        self.purchase_flow_active = False
        self.step_action_in_progress = False
        self.auto_buy_active = False
        self.waiting_for_no_buyable = False
        self.timeout_deadline: float | None = None
        self.pause_reason: str | None = None
        self.no_buyable_since: float | None = None
        self.purchase_counts = {category: 0 for category in PURCHASE_CATEGORIES}
        self.purchase_spent_by_category = {
            category: 0 for category in PURCHASE_CATEGORIES
        }
        self.unknown_cost_by_category = {
            category: 0 for category in PURCHASE_CATEGORIES
        }
        self.total_spent = 0
        self.unknown_cost_purchases = 0
        self.initial_enabled_categories = set(PURCHASE_CATEGORIES)
        self.load_purchase_state()
        self.vision_thread = QThread(self)
        self.vision_worker = VisionWorker()
        self.vision_worker.moveToThread(self.vision_thread)
        self.analysis_requested.connect(self.vision_worker.analyze_frame)
        self.vision_worker.analysis_ready.connect(self.on_analysis_ready)
        self.vision_worker.analysis_failed.connect(self.on_analysis_failed)
        self.vision_thread.finished.connect(self.vision_worker.deleteLater)
        self.vision_thread.start()

        self.capture_timer = QTimer(self)
        self.capture_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.capture_timer.setInterval(round(1000 / CAPTURE_FPS))
        self.capture_timer.timeout.connect(self.update_live_frame)
        self.market_scan_timer = QTimer(self)
        self.market_scan_timer.setInterval(PASSIVE_SCAN_INTERVAL_MS)
        self.market_scan_timer.timeout.connect(self.scan_current_frame)
        self.refresh_countdown_timer = QTimer(self)
        self.refresh_countdown_timer.setInterval(1000)
        self.refresh_countdown_timer.timeout.connect(self.update_timeout_countdown)

        self.preview = QLabel("Select a window and start viewing, or open a screenshot.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(500, 300)
        self.preview.setStyleSheet("background: #17212b; color: #d7e1ea;")

        self.status = QLabel("Live viewing is passive. Start auto-buy to purchase.")
        self.status.setStyleSheet("font-weight: bold; color: #a33;")
        self.input_diagnostic_label = QLabel(
            "Input diagnostics: no target click attempted yet."
        )
        self.input_diagnostic_label.setWordWrap(True)
        self.input_diagnostic_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.input_diagnostic_label.setStyleSheet(
            "font-weight: bold; color: #555;"
        )
        self.target_verification_label = QLabel(
            "Target verification: no selected offer."
        )
        self.target_verification_label.setWordWrap(True)
        self.target_verification_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self.target_verification_label.setStyleSheet(
            "font-weight: bold; color: #555;"
        )

        self.window_selector = QComboBox()
        self.window_selector.setMinimumWidth(280)
        self.refresh_windows_button = QPushButton("Refresh windows")
        self.refresh_windows_button.clicked.connect(self.refresh_windows)
        self.start_view_button = QPushButton("Start viewing")
        self.start_view_button.clicked.connect(self.start_viewing)
        self.stop_view_button = QPushButton("Stop viewing")
        self.stop_view_button.setEnabled(False)
        self.stop_view_button.clicked.connect(self.stop_viewing)

        self.open_button = QPushButton("Open screenshot")
        self.open_button.clicked.connect(self.open_image)
        self.analyze_button = QPushButton("Analyze current frame")
        self.analyze_button.setEnabled(False)
        self.analyze_button.clicked.connect(self.analyze)
        self.auto_buy_button = QPushButton("Auto-buy: OFF")
        self.auto_buy_button.setCheckable(True)
        self.auto_buy_button.setEnabled(False)
        self.auto_buy_button.setStyleSheet(
            "QPushButton { background-color: #c94c4c; color: white; "
            "font-weight: bold; padding: 6px 12px; border-radius: 4px; }"
            "QPushButton:checked { background-color: #2e9d57; }"
            "QPushButton:disabled { background-color: #888; color: #eee; }"
        )
        self.auto_buy_button.toggled.connect(self.toggle_auto_buy)
        self.refresh_override_button = QPushButton("refresh")
        self.refresh_override_button.setEnabled(False)
        self.refresh_override_button.setStyleSheet(
            "QPushButton { background-color: #9bd8f5; color: #17324d; "
            "font-weight: bold; padding: 6px 12px; border-radius: 4px; }"
            "QPushButton:disabled { background-color: #dcecf4; color: #71808a; }"
        )
        self.refresh_override_button.clicked.connect(
            self.override_refresh_wait
        )

        self.purchase_option_checkboxes: dict[str, QCheckBox] = {}
        purchase_options = QHBoxLayout()
        purchase_options.addWidget(QLabel("Purchase:"))
        for category in PURCHASE_CATEGORIES:
            checkbox = QCheckBox(category)
            checkbox.setChecked(category in self.initial_enabled_categories)
            checkbox.toggled.connect(
                self.on_purchase_option_toggled
            )
            self.purchase_option_checkboxes[category] = checkbox
            purchase_options.addWidget(checkbox)

        self.debug_controls_toggle = QCheckBox("Debug controls")
        self.debug_controls = QWidget()
        debug_panel_layout = QVBoxLayout(self.debug_controls)
        debug_panel_layout.setContentsMargins(0, 0, 0, 0)
        debug_layout = QHBoxLayout()
        debug_layout.setContentsMargins(0, 0, 0, 0)
        debug_layout.addWidget(QLabel("Window:"))
        debug_layout.addWidget(self.window_selector)
        debug_layout.addWidget(self.refresh_windows_button)
        debug_layout.addWidget(self.start_view_button)
        debug_layout.addWidget(self.stop_view_button)
        debug_layout.addWidget(self.open_button)
        debug_layout.addWidget(self.analyze_button)
        debug_panel_layout.addLayout(debug_layout)
        self.debug_controls_toggle.toggled.connect(
            self.set_debug_controls_visible
        )
        self.debug_controls.setVisible(False)

        # Kept off-layout for the existing verified-action test helpers.
        self.step_click_checkbox = QCheckBox("Enable supervised buying")
        self.step_click_checkbox.setEnabled(False)
        self.step_click_checkbox.toggled.connect(self.set_step_clicks_enabled)
        self.step_button = QPushButton("Buy next target (2 verified clicks)")
        self.step_button.setEnabled(False)
        self.step_button.clicked.connect(self.perform_next_action)
        self.step_click_checkbox.hide()
        self.step_button.hide()
        self.click_status_label = QLabel("Auto-buy: stopped")
        self.click_status_label.setStyleSheet("font-weight: bold; color: #a33;")
        self.page_label = QLabel("Page: UNKNOWN")
        self.page_label.setStyleSheet("font-weight: bold; color: #a33;")
        self.silver_label = QLabel("Silver: —")
        self.refresh_timer_label = QLabel("Refreshes in: —")
        self.purchase_statistics_label = QLabel()
        self.purchase_statistics_label.setWordWrap(True)
        self.total_spent_label = QLabel()
        self.total_spent_label.setStyleSheet(
            "font-size: 11pt; font-weight: bold; color: #103f80; padding: 0 8px;"
        )
        self.persistence_status_label = QLabel()
        self.persistence_status_label.setWordWrap(True)
        self.persistence_status_label.setStyleSheet(
            "font-weight: bold; color: #a33;"
        )
        for debug_label in (
            self.status,
            self.click_status_label,
            self.page_label,
            self.silver_label,
            self.input_diagnostic_label,
            self.target_verification_label,
            self.persistence_status_label,
        ):
            debug_label.hide()
            debug_panel_layout.addWidget(debug_label)
        self.debug_details_labels = (
            self.status,
            self.click_status_label,
            self.page_label,
            self.silver_label,
            self.input_diagnostic_label,
            self.target_verification_label,
            self.persistence_status_label,
        )
        self.update_persistence_status()

        controls = QHBoxLayout()
        controls.addWidget(self.auto_buy_button)
        controls.addLayout(purchase_options)
        controls.addWidget(self.total_spent_label)
        controls.addStretch()
        controls.addWidget(self.refresh_override_button)
        controls.addWidget(self.debug_controls_toggle)

        self.results = QTableWidget(0, 5)
        self.results.setHorizontalHeaderLabels(
            ["Market offer", "Rarity", "Cost", "Status", "Name confidence"]
        )
        self.results.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.results.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.results.horizontalHeader().setStretchLastSection(True)

        self.purchase_statistics_table = PurchaseStatisticsTable(
            len(PURCHASE_CATEGORIES) + 1, 3
        )
        self.purchase_statistics_table.setHorizontalHeaderLabels(
            ["Offer type", "Bought", "Silver spent"]
        )
        self.purchase_statistics_table.horizontalHeader().setStyleSheet(
            "QHeaderView::section { border-bottom: 1px solid palette(mid); "
            "padding: 3px 6px; }"
        )
        self.purchase_statistics_table.verticalHeader().hide()
        self.purchase_statistics_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        self.purchase_statistics_table.setSelectionMode(
            QTableWidget.SelectionMode.NoSelection
        )
        self.purchase_statistics_table.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.purchase_statistics_table.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.purchase_statistics_table.verticalHeader().setDefaultSectionSize(22)
        self.purchase_statistics_table.horizontalHeader().setFixedHeight(24)
        self.purchase_statistics_table.horizontalHeader().setStretchLastSection(
            True
        )
        self.purchase_statistics_table.setFixedHeight(118)
        self.purchase_statistics_table.verticalScrollBar().setRange(0, 0)
        self.purchase_statistics_table.horizontalScrollBar().setRange(0, 0)
        self.purchase_statistics_label.hide()
        self.update_purchase_statistics()

        layout = QVBoxLayout()
        layout.addLayout(controls)
        layout.addWidget(self.debug_controls)
        layout.addWidget(self.preview, 3)
        layout.addWidget(self.refresh_timer_label)
        layout.addWidget(self.purchase_statistics_table)
        layout.addWidget(self.results, 2)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)
        self.refresh_windows()

    def selected_raid_handle(self) -> int | None:
        handle = self.window_selector.currentData()
        title = self.window_selector.currentText().strip().casefold()
        if handle is None or not (
            title == "raid: shadow legends"
            or title.startswith("raid: shadow legends ")
        ):
            return None
        return int(handle)

    def set_input_diagnostic(self, message: str, *, error: bool = False) -> None:
        color = "#a33" if error else "#555"
        self.input_diagnostic_label.setStyleSheet(
            f"font-weight: bold; color: {color};"
        )
        self.input_diagnostic_label.setText(f"Input diagnostics: {message}")

    def set_debug_controls_visible(self, visible: bool) -> None:
        self.debug_controls.setVisible(visible)
        for label in self.debug_details_labels:
            label.setVisible(visible)

    def toggle_auto_buy(self, enabled: bool) -> None:
        if not enabled:
            self.stop_auto_buy(stop_vision=True)
            return

        if self.selected_raid_handle() is None:
            self.auto_buy_button.blockSignals(True)
            self.auto_buy_button.setChecked(False)
            self.auto_buy_button.blockSignals(False)
            self.status.setText(
                "Auto-buy requires the Raid: Shadow Legends window."
            )
            return

        self.auto_buy_active = True
        self.market_scan_timer.setInterval(AUTO_BUY_SCAN_INTERVAL_MS)
        self.waiting_for_no_buyable = False
        self.refresh_override_button.setEnabled(False)
        self.timeout_deadline = None
        self.pause_reason = None
        self.no_buyable_since = None
        self.processed_card_keys.clear()
        self.pending_offer = None
        self.pending_card_key = None
        self.last_get_offer = None
        self.last_get_card_key = None
        self.awaiting_market_return = False
        self.champion_close_attempt_count = 0
        self.purchase_flow_active = True
        self.step_action_in_progress = False
        self.auto_buy_button.setText("Auto-buy: ON")
        self.click_status_label.setText("Auto-buy: starting vision")
        self.click_status_label.setStyleSheet(
            "font-weight: bold; color: #8a5700;"
        )

        if self.window_capture is None:
            self.start_viewing()
            if self.window_capture is None:
                self.stop_auto_buy()
                return
            self.purchase_flow_active = True
            self.click_status_label.setText("Auto-buy: starting vision")
            self.click_status_label.setStyleSheet(
                "font-weight: bold; color: #8a5700;"
            )

        if not self.market_scan_timer.isActive():
            self.market_scan_timer.start()
        self.scan_current_frame()

    def stop_auto_buy(self, *, stop_vision: bool = False) -> None:
        was_paused = self.waiting_for_no_buyable
        self.auto_buy_active = False
        self.market_scan_timer.setInterval(PASSIVE_SCAN_INTERVAL_MS)
        self.waiting_for_no_buyable = False
        self.refresh_override_button.setEnabled(False)
        self.timeout_deadline = None
        self.pause_reason = None
        self.no_buyable_since = None
        self.refresh_countdown_timer.stop()
        self.pending_offer = None
        self.pending_card_key = None
        self.last_get_offer = None
        self.last_get_card_key = None
        self.awaiting_market_return = False
        self.champion_close_attempt_count = 0
        self.purchase_flow_active = False
        self.step_action_in_progress = False
        self.analysis_requested_for_step = False
        self.step_requested_after_scan = False
        self.auto_buy_button.blockSignals(True)
        self.auto_buy_button.setChecked(False)
        self.auto_buy_button.blockSignals(False)
        self.auto_buy_button.setText("Auto-buy: OFF")
        self.click_status_label.setText("Auto-buy: stopped")
        self.click_status_label.setStyleSheet(
            "font-weight: bold; color: #a33;"
        )
        if stop_vision:
            self.stop_viewing()
        elif was_paused and self.window_capture is None:
            self.start_view_button.setEnabled(self.window_selector.count() > 0)
            self.stop_view_button.setEnabled(False)
            self.window_selector.setEnabled(True)
            self.refresh_windows_button.setEnabled(True)
            self.preview.setText(
                "Capture is paused. Turn Auto-buy on to resume."
            )
        if (
            self.window_capture is not None
            and not self.market_scan_timer.isActive()
        ):
            self.market_scan_timer.start()
        self.refresh_step_click_controls()

    def on_purchase_options_changed(self, _checked: bool = False) -> None:
        self.no_buyable_since = None
        if not self.auto_buy_active:
            return
        if self.waiting_for_no_buyable:
            self.refresh_countdown_timer.stop()
            self.waiting_for_no_buyable = False
            self.refresh_override_button.setEnabled(False)
            self.timeout_deadline = None
            self.pause_reason = None
            self.processed_card_keys.clear()
            self.purchase_flow_active = True
            self.start_viewing()
            if self.window_capture is None:
                self.stop_auto_buy()
                return
            self.purchase_flow_active = True
            self.click_status_label.setText("Auto-buy: scanning Market")
            return
        self.scan_current_frame()

    def enabled_purchase_categories(self) -> set[str]:
        return {
            category
            for category, checkbox in self.purchase_option_checkboxes.items()
            if checkbox.isChecked()
        }

    def load_purchase_state(self) -> None:
        raw_state = self.settings.value("purchaseTracker/state", "")
        if not raw_state:
            return
        try:
            state = json.loads(str(raw_state))
            if not isinstance(state, dict):
                raise ValueError("stored purchase state is not an object")

            for key, target in (
                ("counts", self.purchase_counts),
                ("spent_by_category", self.purchase_spent_by_category),
                ("unknown_cost_by_category", self.unknown_cost_by_category),
            ):
                values = state.get(key, {})
                if not isinstance(values, dict):
                    raise ValueError(f"stored {key} is not an object")
                for category in PURCHASE_CATEGORIES:
                    value = values.get(category, 0)
                    if type(value) is not int or value < 0:
                        raise ValueError(
                            f"stored {key} value for {category} is invalid"
                        )
                    target[category] = value

            for key, attribute in (
                ("total_spent", "total_spent"),
                ("unknown_cost_purchases", "unknown_cost_purchases"),
            ):
                value = state.get(key, 0)
                if type(value) is not int or value < 0:
                    raise ValueError(f"stored {key} is invalid")
                setattr(self, attribute, value)

            enabled = state.get("enabled_categories", list(PURCHASE_CATEGORIES))
            if not isinstance(enabled, list) or any(
                category not in PURCHASE_CATEGORIES for category in enabled
            ):
                raise ValueError("stored purchase category selection is invalid")
            self.initial_enabled_categories = set(enabled)
        except (TypeError, ValueError, json.JSONDecodeError) as error:
            self.persistence_warning = f"Saved purchase data could not be loaded: {error}"
            return

        if self.settings.status() != QSettings.Status.NoError:
            self.persistence_warning = (
                "Saved purchase settings could not be read from local settings."
            )

    def save_purchase_state(self) -> None:
        state = {
            "counts": self.purchase_counts,
            "spent_by_category": self.purchase_spent_by_category,
            "unknown_cost_by_category": self.unknown_cost_by_category,
            "total_spent": self.total_spent,
            "unknown_cost_purchases": self.unknown_cost_purchases,
            "enabled_categories": sorted(self.enabled_purchase_categories()),
        }
        try:
            self.settings.setValue(
                "purchaseTracker/state", json.dumps(state, sort_keys=True)
            )
            self.settings.sync()
        except (OSError, TypeError, ValueError) as error:
            self.persistence_warning = (
                f"Purchase data could not be saved: {error}"
            )
            self.update_persistence_status()
            return
        if self.settings.status() != QSettings.Status.NoError:
            self.persistence_warning = (
                "Purchase data could not be saved to local settings."
            )
        else:
            self.persistence_warning = None
        self.update_persistence_status()

    def update_persistence_status(self) -> None:
        if not hasattr(self, "persistence_status_label"):
            return
        if self.persistence_warning:
            self.persistence_status_label.setStyleSheet(
                "font-weight: bold; color: #a33;"
            )
            self.persistence_status_label.setText(self.persistence_warning)
        else:
            self.persistence_status_label.setStyleSheet(
                "font-weight: bold; color: #188a42;"
            )
            self.persistence_status_label.setText(
                "Purchase data is stored locally when updated."
            )
        if hasattr(self, "purchase_statistics_table"):
            self.purchase_statistics_table.setToolTip(
                self.persistence_warning or "Purchase totals are saved locally."
            )

    def on_purchase_option_toggled(self, checked: bool) -> None:
        self.on_purchase_options_changed(checked)
        self.save_purchase_state()

    def update_purchase_statistics(self) -> None:
        rows = [
            (
                category,
                str(self.purchase_counts[category]),
                f"{self.purchase_spent_by_category[category]:,}"
                + (
                    f"  (+{self.unknown_cost_by_category[category]} unknown)"
                    if self.unknown_cost_by_category[category]
                    else ""
                ),
            )
            for category in PURCHASE_CATEGORIES
        ]
        self.purchase_statistics_table.setRowCount(len(rows))
        for row, values in enumerate(rows):
            self.purchase_statistics_table.setRowHeight(row, 22)
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight
                        | Qt.AlignmentFlag.AlignVCenter
                    )
                self.purchase_statistics_table.setItem(row, column, item)
        self.purchase_statistics_table.verticalScrollBar().setRange(0, 0)
        self.purchase_statistics_table.horizontalScrollBar().setRange(0, 0)
        total_spent = f"Total spent: {self.total_spent:,} silver"
        if self.unknown_cost_purchases:
            total_spent += f" (+{self.unknown_cost_purchases} unknown cost)"
        self.total_spent_label.setText(total_spent)
        self.purchase_statistics_label.setText("")

    def current_state_text(self) -> str:
        if self.persistence_warning:
            return "Settings error"
        status_text = self.status.text().casefold()
        if any(
            error_text in status_text
            for error_text in (
                "analysis failed",
                "click not confirmed",
                "click aborted",
                "purchase stopped",
                "live capture stopped",
                "could not start",
                "auto-buy requires",
            )
        ):
            return "Error · check details"
        if self.waiting_for_no_buyable and self.timeout_deadline is not None:
            remaining = max(
                0, math.ceil(self.timeout_deadline - time.monotonic())
            )
            minutes, seconds = divmod(remaining, 60)
            countdown = f"{minutes:02d}:{seconds:02d}"
            return f"Waiting for refresh in {countdown}"
        if self.auto_buy_active:
            if self.awaiting_market_return:
                return "Confirming purchase"
            if self.pending_offer is not None:
                return "Verifying offer"
            if self.is_market_page is False:
                return "Market unavailable"
            return "Scanning Market"
        if self.window_capture is not None:
            return "Viewing"
        return "Idle"

    def current_state_tooltip(self) -> str:
        details = [
            self.status.text(),
            self.input_diagnostic_label.text(),
            self.target_verification_label.text(),
        ]
        if self.persistence_warning:
            details.append(self.persistence_warning)
        return "\n\n".join(detail for detail in details if detail)

    def record_verified_purchase(self, offer: MarketOffer) -> None:
        category = purchase_category(offer)
        if category is not None:
            self.purchase_counts[category] += 1
        cost = parse_offer_cost(offer.cost) if offer.cost is not None else None
        if cost is None:
            self.unknown_cost_purchases += 1
            if category is not None:
                self.unknown_cost_by_category[category] += 1
        else:
            self.total_spent += cost
            if category is not None:
                self.purchase_spent_by_category[category] += cost
        self.update_purchase_statistics()
        self.save_purchase_state()

    def start_no_buyable_timeout(self) -> None:
        self.waiting_for_no_buyable = True
        self.refresh_override_button.setEnabled(True)
        self.pause_reason = "no_buyable"
        self.timeout_deadline = time.monotonic() + NO_BUYABLE_PAUSE_SECONDS
        self.refresh_countdown_timer.start()
        self.pause_live_processing()
        self.update_timeout_countdown()
        self.status.setText(
            "No buyable offers were detected for 5 seconds. Capture and "
            "vision are paused for 15 minutes."
        )

    def start_market_refresh_wait(self) -> bool:
        if self.analysis is None or not self.analysis.is_market_page:
            return False
        seconds = refresh_seconds(self.analysis.refresh_timer)
        if seconds is None:
            self.set_input_diagnostic(
                "No selected offer categories remain, but the Market refresh "
                "timer could not be read; continuing to scan.",
                error=True,
            )
            return False
        self.waiting_for_no_buyable = True
        self.refresh_override_button.setEnabled(True)
        self.pause_reason = "market_refresh"
        self.timeout_deadline = (
            time.monotonic() + seconds + MARKET_REFRESH_GRACE_SECONDS
        )
        self.refresh_countdown_timer.start()
        self.pause_live_processing()
        self.update_timeout_countdown()
        self.status.setText(
            "No remaining offer matches the selected categories. Capture and "
            "vision are paused until the Market refresh."
        )
        return True

    def pause_live_processing(self) -> None:
        self.invalidate_analysis_requests()
        self.analysis_in_flight = False
        self.capture_timer.stop()
        self.market_scan_timer.stop()
        if self.window_capture is not None:
            self.window_capture.stop()
            self.window_capture = None
        self.current_frame = None
        self.analyze_button.setEnabled(False)
        self.start_view_button.setEnabled(False)
        self.stop_view_button.setEnabled(False)
        self.window_selector.setEnabled(False)
        self.refresh_windows_button.setEnabled(False)
        pause_message = (
            "Market refresh wait"
            if self.pause_reason == "market_refresh"
            else "No-buyable timeout"
        )
        self.preview.setText(f"{pause_message} — capture and vision paused.")

    def update_timeout_countdown(self) -> None:
        if not self.auto_buy_active or self.timeout_deadline is None:
            self.refresh_countdown_timer.stop()
            return
        remaining = max(0, math.ceil(self.timeout_deadline - time.monotonic()))
        hours, remainder = divmod(remaining, 3600)
        minutes, seconds = divmod(remainder, 60)
        countdown = (
            f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            if hours
            else f"{minutes:02d}:{seconds:02d}"
        )
        if self.pause_reason == "market_refresh":
            self.refresh_timer_label.setText(
                f"Waiting for refresh in: {countdown}"
            )
            self.click_status_label.setText(
                f"Auto-buy: waiting for Market refresh ({countdown})"
            )
        else:
            self.refresh_timer_label.setText(
                f"Waiting for refresh in: {countdown}"
            )
            self.click_status_label.setText(
                f"Auto-buy: paused ({countdown})"
            )
        self.render_preview()
        if remaining > 0:
            return

        self.resume_auto_buy_after_refresh()

    def override_refresh_wait(self) -> None:
        if not self.auto_buy_active or not self.waiting_for_no_buyable:
            return
        self.resume_auto_buy_after_refresh(overridden=True)

    def resume_auto_buy_after_refresh(self, *, overridden: bool = False) -> None:
        resumed_after = self.pause_reason
        self.refresh_countdown_timer.stop()
        self.timeout_deadline = None
        self.waiting_for_no_buyable = False
        self.refresh_override_button.setEnabled(False)
        self.pause_reason = None
        self.no_buyable_since = None
        self.processed_card_keys.clear()
        self.purchase_flow_active = True
        if overridden:
            resume_message = "Auto-buy: refresh override; restarting capture"
        elif resumed_after == "market_refresh":
            resume_message = "Auto-buy: Market refresh elapsed; restarting capture"
        else:
            resume_message = "Auto-buy: timeout elapsed; restarting capture"
        self.click_status_label.setText(resume_message)
        self.start_viewing()
        if self.window_capture is None:
            self.stop_auto_buy()
            return
        self.purchase_flow_active = True
        self.click_status_label.setText("Auto-buy: scanning Market")

    def set_step_clicks_enabled(self, enabled: bool) -> None:
        if enabled and (
            self.window_capture is None or self.selected_raid_handle() is None
        ):
            self.step_click_checkbox.blockSignals(True)
            self.step_click_checkbox.setChecked(False)
            self.step_click_checkbox.blockSignals(False)
            self.status.setText(
                "Start live viewing of Raid: Shadow Legends before enabling clicks."
            )
            return

        if not enabled:
            self.step_action_in_progress = False
            self.step_requested_after_scan = False
            self.analysis_requested_for_step = False
            self.purchase_flow_active = False
            self.pending_offer = None
            self.pending_card_key = None
            self.processed_card_keys.clear()
            self.last_get_offer = None
            self.last_get_card_key = None
            self.awaiting_market_return = False
            self.champion_close_attempt_count = 0

        self.click_status_label.setText(
            "Clicking: ARMED — supervised purchases only"
            if enabled
            else "Clicking: DISABLED"
        )
        self.click_status_label.setStyleSheet(
            "font-weight: bold; color: #a33;"
            if not enabled
            else "font-weight: bold; color: #8a5700;"
        )
        self.refresh_step_click_controls()
        self.update_target_verification_status()

    def update_target_verification_status(self) -> None:
        if self.pending_offer is not None:
            if self.analysis is None:
                status = (
                    f"Target verification: waiting to analyze "
                    f"{self.pending_offer.name}."
                )
                color = "#8a5700"
            else:
                button, reason = verify_get_button(
                    self.analysis, self.pending_offer
                )
                if button is None:
                    status = (
                        f"Target verification: {self.pending_offer.name} not "
                        f"verified — {reason}."
                    )
                    color = "#a33"
                else:
                    status = (
                        f"Target verification: {self.pending_offer.name}'s "
                        "Get screen verified."
                    )
                    color = "#188a42"
        elif self.awaiting_market_return:
            is_champion = (
                self.last_get_offer is not None
                and self.last_get_offer.name.casefold()
                not in {"mystery shard", "ancient shard"}
            )
            if not is_champion:
                status = (
                    "Purchase verification: waiting for the selected Market "
                    "card to show Purchased."
                )
                color = "#8a5700"
            elif self.analysis is None or self.last_get_offer is None:
                status = (
                    f"Champion close: waiting to verify "
                    f"{self.last_get_offer.name if self.last_get_offer else 'selected champion'}'s detail screen."
                )
                color = "#8a5700"
            else:
                close_button, reason = verify_champion_detail_screen(
                    self.analysis, self.last_get_offer
                )
                if close_button is None:
                    status = f"Champion close not verified — {reason}."
                    color = "#a33"
                else:
                    x, y, width, height = close_button.bounds
                    status = (
                        f"Champion close verified at "
                        f"({x + width // 2}, {y + height // 2}); "
                        f"{self.champion_close_attempt_count} click(s) sent."
                    )
                    color = "#188a42"
        else:
            status = "Target verification: no selected offer."
            color = "#555"
        self.target_verification_label.setText(status)
        self.target_verification_label.setStyleSheet(
            f"font-weight: bold; color: {color};"
        )

    def _next_unprocessed_offer(self) -> tuple[MarketOffer, tuple[int, bool]] | None:
        if self.analysis is None:
            return None
        enabled_categories = self.enabled_purchase_categories()
        for offer in self.analysis.offers:
            category = purchase_category(offer)
            if category not in enabled_categories:
                continue
            if not offer_has_confident_market_evidence(self.analysis, offer):
                continue
            card_key = offer_card_position(
                offer, self.analysis.image_width, self.analysis.image_height
            )
            if card_key not in self.processed_card_keys:
                return offer, card_key
        return None

    def refresh_step_click_controls(self) -> None:
        self.step_button.setEnabled(False)
        self.update_target_verification_status()
        if self.auto_buy_active:
            if self.waiting_for_no_buyable:
                return
            if self.step_action_in_progress:
                return
            if self.window_capture is None or self.selected_raid_handle() is None:
                self.click_status_label.setText(
                    "Auto-buy: locked — live Raid required"
                )
                self.click_status_label.setStyleSheet(
                    "font-weight: bold; color: #a33;"
                )
            elif self.purchase_flow_active:
                self.click_status_label.setText(
                    "Auto-buy: verifying next purchase action"
                )
                self.click_status_label.setStyleSheet(
                    "font-weight: bold; color: #8a5700;"
                )
            else:
                self.click_status_label.setText("Auto-buy: scanning Market")
                self.click_status_label.setStyleSheet(
                    "font-weight: bold; color: #188a42;"
                )
            return

        self.click_status_label.setStyleSheet(
            "font-weight: bold; color: #a33;"
        )
        if not self.step_click_checkbox.isChecked():
            return
        if self.step_action_in_progress:
            return
        if self.window_capture is None or self.selected_raid_handle() is None:
            self.click_status_label.setText("Clicking: LOCKED — live Raid required")
            return
        if self.purchase_flow_active:
            if self.awaiting_market_return:
                if self.last_get_offer is not None and (
                    self.last_get_offer.name.casefold()
                    not in {"mystery shard", "ancient shard"}
                ):
                    close_button = (
                        verify_champion_detail_screen(
                            self.analysis, self.last_get_offer
                        )[0]
                        if self.analysis is not None
                        else None
                    )
                    if close_button is None:
                        status = "Buying: champion close X not verified"
                    elif self.champion_close_attempt_count == 0:
                        status = "Buying: close X verified; click pending"
                    else:
                        status = "Buying: retrying verified close X"
                else:
                    status = (
                        "Buying: waiting for the selected offer to show Purchased"
                    )
            elif self.pending_offer is not None:
                status = (
                    f"Buying: waiting for {self.pending_offer.name}'s "
                    "verified Get screen"
                )
            else:
                status = "Buying: opening the selected eligible offer"
            self.click_status_label.setText(status)
            self.click_status_label.setStyleSheet(
                "font-weight: bold; color: #8a5700;"
            )
            return
        if self.analysis is None:
            self.click_status_label.setText(
                "Ready: scan the live Raid view before the next click"
            )
            self.click_status_label.setStyleSheet(
                "font-weight: bold; color: #8a5700;"
            )
            self.step_button.setEnabled(True)
            return
        if self.awaiting_market_return:
            if self.last_get_offer is None or self.last_get_card_key is None:
                self.click_status_label.setText(
                    "Recheck: selected offer identity was lost; no click is allowed"
                )
                self.click_status_label.setStyleSheet(
                    "font-weight: bold; color: #8a5700;"
                )
                self.step_button.setEnabled(True)
                return
            if market_offer_is_purchased(
                self.analysis, self.last_get_offer, self.last_get_card_key
            ):
                status = (
                    f"Ready: verify {self.last_get_offer.name}'s Purchased "
                    "status on a fresh scan"
                )
                color = "#188a42"
            else:
                status = (
                    "Recheck: scan for the selected offer to show Purchased; "
                    "no target click will be sent until verified"
                )
                color = "#8a5700"
            self.click_status_label.setText(status)
            self.click_status_label.setStyleSheet(
                f"font-weight: bold; color: {color};"
            )
            self.step_button.setEnabled(True)
            return

        if self.pending_offer is not None:
            get_button, verification_error = verify_get_button(
                self.analysis, self.pending_offer
            )
            if get_button is None:
                self.click_status_label.setText(
                    f"Target not verified: {verification_error}"
                )
                self.click_status_label.setStyleSheet(
                    "font-weight: bold; color: #8a5700;"
                )
                self.step_button.setEnabled(True)
                return
            self.click_status_label.setText(
                f"Ready: click Get for {self.pending_offer.name}"
            )
            self.click_status_label.setStyleSheet(
                "font-weight: bold; color: #188a42;"
            )
            self.step_button.setEnabled(True)
            return

        next_offer = self._next_unprocessed_offer()
        if next_offer is None:
            self.click_status_label.setText(
                "Ready: rescan Raid for a confidently detected eligible target"
            )
            self.click_status_label.setStyleSheet(
                "font-weight: bold; color: #8a5700;"
            )
            self.step_button.setEnabled(True)
            return
        offer, _ = next_offer
        page_note = "" if self.analysis.is_market_page else " (page unverified)"
        self.click_status_label.setText(
            f"Ready: open detected target {offer.name}{page_note}"
        )
        self.click_status_label.setStyleSheet(
            "font-weight: bold; color: #188a42;"
        )
        self.step_button.setEnabled(True)

    def perform_next_action(self) -> None:
        if (
            not (self.auto_buy_active or self.step_click_checkbox.isChecked())
            or self.step_action_in_progress
            or self.window_capture is None
            or (
                not self.auto_buy_active
                and not self.step_button.isEnabled()
            )
        ):
            return

        handle = self.selected_raid_handle()
        if handle is None:
            message = "Click aborted: only the Raid window is permitted."
            self.set_input_diagnostic(message, error=True)
            self.status.setText(message)
            self.refresh_step_click_controls()
            return

        self.step_action_in_progress = True
        self.purchase_flow_active = True
        self.step_button.setEnabled(False)
        if self.analysis_in_flight:
            self.step_requested_after_scan = True
            self.status.setText(
                "Purchase queued. The current scan will finish, then a fresh "
                "frame will be checked before opening the selected offer. "
                "Uncheck supervised buying to cancel."
            )
            return

        self._request_fresh_step_analysis()

    def _request_fresh_step_analysis(self) -> None:
        if (
            not self.step_action_in_progress
            or not (
                self.auto_buy_active or self.step_click_checkbox.isChecked()
            )
            or self.window_capture is None
        ):
            self._cancel_step_action(
                "Purchase cancelled: supervised buying or live capture is unavailable."
            )
            return
        try:
            frame = self.window_capture.latest_frame()
        except RuntimeError as error:
            self._cancel_step_action(f"Click aborted: {error}")
            return
        if frame is None:
            self._cancel_step_action(
                "Click aborted: waiting for a fresh Raid capture frame."
            )
            return

        self.current_frame = frame
        self.source_pixmap = self.pixmap_from_bgr(frame)
        self.render_preview()
        self.status.setText("Checking a fresh frame before the requested click.")
        if not self._request_analysis(frame, for_step=True):
            self._cancel_step_action(
                "Click aborted: another frame is still being analyzed."
            )

    def _request_analysis(
        self, frame: np.ndarray, *, for_step: bool = False
    ) -> bool:
        if self.waiting_for_no_buyable or self.analysis_in_flight:
            return False
        self.analysis_in_flight = True
        self.analysis_requested_for_step = for_step
        self.analyze_button.setEnabled(False)
        self.refresh_step_click_controls()
        expected_name = (
            self.pending_offer.name
            if self.pending_offer is not None
            and self.pending_offer.name.casefold()
            not in {"mystery shard", "ancient shard"}
            else (
                self.last_get_offer.name
                if self.awaiting_market_return
                and self.last_get_offer is not None
                and self.last_get_offer.name.casefold()
                not in {"mystery shard", "ancient shard"}
                else None
            )
        )
        self.analysis_requested.emit(
            self.analysis_generation, frame.copy(), expected_name
        )
        return True

    def invalidate_analysis_requests(self) -> None:
        self.analysis_generation += 1
        self.analysis_requested_for_step = False
        self.step_requested_after_scan = False
        self.step_action_in_progress = False
        self.purchase_flow_active = False

    @Slot(int, object)
    def on_analysis_ready(
        self, generation: int, analysis: MarketAnalysis
    ) -> None:
        if generation != self.analysis_generation:
            self.analysis_in_flight = False
            self.analysis_requested_for_step = False
            self.step_requested_after_scan = False
            self.step_action_in_progress = False
            self.step_click_checkbox.setEnabled(
                self.window_capture is not None
                and self.selected_raid_handle() is not None
            )
            self.analyze_button.setEnabled(self.current_frame is not None)
            self.refresh_step_click_controls()
            return

        for_step = self.analysis_requested_for_step
        self.analysis_requested_for_step = False
        self.analysis_in_flight = False
        self.analyze_button.setEnabled(self.current_frame is not None)
        self.analysis = analysis
        self.is_market_page = analysis.is_market_page
        self.populate_results(analysis)
        if not for_step:
            self.refresh_step_click_controls()
        self.update_market_summary(analysis)
        self.render_preview()

        page_details = ""
        if self.is_verified_target_confirmation():
            page_message = "Selected target's Get screen verified."
        elif self.pending_offer is not None:
            page_message = (
                f"Target not verified: "
                f"{verify_get_button(analysis, self.pending_offer)[1]}."
            )
        elif self.awaiting_market_return:
            is_champion = (
                self.last_get_offer is not None
                and self.last_get_offer.name.casefold()
                not in {"mystery shard", "ancient shard"}
            )
            if is_champion and self.last_get_offer is not None:
                close_button, reason = verify_champion_detail_screen(
                    analysis, self.last_get_offer
                )
                page_message = (
                    "Champion detail and close X verified; close click pending."
                    if close_button is not None
                    else f"Champion detail not verified: {reason}."
                )
            elif analysis.is_market_page:
                page_message = (
                    "Market is visible; waiting for the selected offer to show "
                    "Purchased."
                )
            else:
                page_message = "Waiting for the purchased offer to update."
        elif self.is_market_page:
            eligible_count = sum(
                offer.classification == "VALID TARGET"
                for offer in analysis.offers
            )
            page_message = "Market page verified."
            page_details = (
                f"{len(analysis.offers)} offer card(s) recognized; "
                f"{eligible_count} meet the name, rarity, and price rules."
            )
        else:
            page_message = "NOT MARKET — interaction locked."
        if (
            self.is_market_page
            and self.pending_offer is None
            and not self.awaiting_market_return
        ):
            self.status.setText(f"{page_message} {page_details}")
        else:
            self.status.setText(page_message)
        if self.step_requested_after_scan:
            self.step_requested_after_scan = False
            self._request_fresh_step_analysis()
            return
        if for_step:
            self.step_action_in_progress = True
            self._execute_next_action()
        elif self.purchase_flow_active:
            if (
                self.pending_offer is not None
                and verified_get_button(analysis, self.pending_offer) is not None
            ):
                self.step_action_in_progress = True
                self._request_fresh_step_analysis()
                return
            if (
                self.awaiting_market_return
                and self.last_get_offer is not None
                and verify_champion_detail_screen(
                    analysis, self.last_get_offer
                )[0]
            ):
                self.step_action_in_progress = True
                self._request_fresh_step_analysis()
                return
            self.step_action_in_progress = True
            self._execute_next_action()

    @Slot(int, str)
    def on_analysis_failed(self, generation: int, message: str) -> None:
        if generation != self.analysis_generation:
            self.analysis_in_flight = False
            self.analysis_requested_for_step = False
            self.step_requested_after_scan = False
            self.step_action_in_progress = False
            self.step_click_checkbox.setEnabled(
                self.window_capture is not None
                and self.selected_raid_handle() is not None
            )
            self.analyze_button.setEnabled(self.current_frame is not None)
            self.refresh_step_click_controls()
            return

        for_step = self.analysis_requested_for_step
        self.analysis_requested_for_step = False
        self.analysis_in_flight = False
        self.analyze_button.setEnabled(self.current_frame is not None)
        self.analysis = None
        self.is_market_page = False
        self.update_market_summary(None)
        self.render_preview()
        self.status.setText(
            f"Analysis failed: {message}. Auto-buy is stopped."
        )
        if for_step or self.step_action_in_progress or self.purchase_flow_active:
            self._cancel_step_action(self.status.text())
        else:
            self.refresh_step_click_controls()

    def _cancel_step_action(self, message: str) -> None:
        self.step_action_in_progress = False
        self.purchase_flow_active = False
        self.analysis_requested_for_step = False
        if self.auto_buy_active:
            self.stop_auto_buy(stop_vision=True)
        self.set_input_diagnostic(message, error=True)
        self.step_click_checkbox.setEnabled(
            self.window_capture is not None
            and self.selected_raid_handle() is not None
        )
        self.status.setText(message)
        self.refresh_step_click_controls()

    def _execute_next_action(self) -> None:
        handle = self.selected_raid_handle()
        if (
            not (self.auto_buy_active or self.step_click_checkbox.isChecked())
            or not self.step_action_in_progress
            or self.window_capture is None
            or handle is None
            or self.analysis is None
        ):
            self._cancel_step_action(
                "Click aborted: live Raid or verified analysis is unavailable."
            )
            return

        action_offer: MarketOffer | None = None
        action_card_key: tuple[int, bool] | None = None
        action_kind = ""
        point: tuple[int, int] | None = None
        try:
            if self.awaiting_market_return:
                if (
                    self.last_get_offer is None
                    or self.last_get_card_key is None
                ):
                    self._cancel_step_action(
                        "Purchase stopped: the selected offer identity was lost "
                        "before its purchase could be verified."
                    )
                    return
                if not market_offer_is_purchased(
                    self.analysis, self.last_get_offer, self.last_get_card_key
                ):
                    if (
                        self.last_get_offer.name.casefold()
                        not in {"mystery shard", "ancient shard"}
                    ):
                        close_button, verification_error = (
                            verify_champion_detail_screen(
                                self.analysis, self.last_get_offer
                            )
                        )
                        if close_button is None:
                            message = (
                                "Champion close click not sent: "
                                f"{verification_error}."
                            )
                            self.set_input_diagnostic(message, error=True)
                            self._wait_for_purchase_update(
                                message
                            )
                            return
                        action_offer = self.last_get_offer
                        x, y, width, height = close_button.bounds
                        point = (x + width // 2, y + height // 2)
                        action_kind = "close"
                    else:
                        self._wait_for_purchase_update()
                        return
                else:
                    purchased_name = self.last_get_offer.name
                    self.processed_card_keys.add(self.last_get_card_key)
                    self.record_verified_purchase(self.last_get_offer)
                    self.awaiting_market_return = False
                    self.last_get_offer = None
                    self.last_get_card_key = None
                    self.champion_close_attempt_count = 0
                    if not self.auto_buy_active:
                        self.purchase_flow_active = False
                    self.step_action_in_progress = False
                    self.populate_results(self.analysis)
                    self.update_market_summary(self.analysis)
                    self.render_preview()
                    self.status.setText(
                        f"Purchase verified: {purchased_name} is marked Purchased."
                        + (
                            " Checking for the next eligible offer."
                            if self.auto_buy_active
                            else " The next eligible target is ready; press the "
                            "button to review and buy it."
                        )
                    )
                    self.set_input_diagnostic(
                        f"Purchase verified: {purchased_name} is marked Purchased "
                        "in its original Market card."
                    )
                    self.refresh_step_click_controls()
                    if self.auto_buy_active:
                        self.purchase_flow_active = True
                        self.step_action_in_progress = True
                        self._request_fresh_step_analysis()
                    return

            if action_kind != "close" and self.pending_offer is None:
                next_offer = self._next_unprocessed_offer()
                if next_offer is None:
                    if self.auto_buy_active:
                        self.step_action_in_progress = False
                        self.purchase_flow_active = True
                        if self.analysis.is_market_page:
                            if market_has_uncertain_buy_candidates(
                                self.analysis, self.enabled_purchase_categories()
                            ):
                                self.no_buyable_since = None
                                self.click_status_label.setText(
                                    "Auto-buy: possible eligible offer not verified; "
                                    "continuing scans"
                                )
                                self.click_status_label.setStyleSheet(
                                    "font-weight: bold; color: #8a5700;"
                                )
                                self.set_input_diagnostic(
                                    "Auto-buy found a possible eligible offer whose "
                                    "purchase or eligibility evidence is incomplete; "
                                    "scanning continues without pausing.",
                                    error=True,
                                )
                                return
                            if not market_has_remaining_selected_offers(
                                self.analysis, self.enabled_purchase_categories()
                            ):
                                if self.start_market_refresh_wait():
                                    self.no_buyable_since = None
                                    return
                        now = time.monotonic()
                        if self.no_buyable_since is None:
                            self.no_buyable_since = now
                        elapsed = now - self.no_buyable_since
                        if elapsed >= NO_BUYABLE_GRACE_SECONDS:
                            self.start_no_buyable_timeout()
                            return
                        self.click_status_label.setText(
                            "Auto-buy: no buyable offers "
                            f"({math.ceil(NO_BUYABLE_GRACE_SECONDS - elapsed)}s "
                            "before timeout)"
                        )
                        self.click_status_label.setStyleSheet(
                            "font-weight: bold; color: #8a5700;"
                        )
                        return
                    self._cancel_step_action(
                        "Click aborted: no confidently detected eligible target "
                        "with a verified cost is available."
                    )
                    return
                self.no_buyable_since = None
                action_offer, action_card_key = next_offer
                point = offer_card_click_point(
                    action_offer,
                    self.analysis.image_width,
                    self.analysis.image_height,
                )
                action_kind = "offer"
            elif action_kind != "close":
                action_offer = self.pending_offer
                action_card_key = self.pending_card_key
                if action_card_key is None:
                    self._cancel_step_action(
                        "Click aborted: the selected offer's Market card "
                        "identity is unavailable."
                    )
                    return
                if action_offer is None:
                    self._cancel_step_action(
                        "Click aborted: the selected offer is no longer available."
                    )
                    return
                category = purchase_category(action_offer)
                if category not in self.enabled_purchase_categories():
                    self._cancel_step_action(
                        f"Purchase stopped: {category or 'offer'} is no longer "
                        "selected for buying. Cancel the open offer manually."
                    )
                    return
                get_button, verification_error = verify_get_button(
                    self.analysis, action_offer
                )
                if get_button is None:
                    grace_remaining: int | None = None
                    if self.auto_buy_active:
                        now = time.monotonic()
                        if self.no_buyable_since is None:
                            self.no_buyable_since = now
                        elapsed = now - self.no_buyable_since
                        if elapsed >= NO_BUYABLE_GRACE_SECONDS:
                            self.start_no_buyable_timeout()
                            return
                        grace_remaining = math.ceil(
                            NO_BUYABLE_GRACE_SECONDS - elapsed
                        )
                    self._wait_for_purchase_update(
                        f"Target not verified: {verification_error}. "
                        "No click was sent."
                    )
                    if grace_remaining is not None:
                        self.click_status_label.setText(
                            "Auto-buy: target not verified "
                            f"({grace_remaining}s before timeout)"
                        )
                        self.click_status_label.setStyleSheet(
                            "font-weight: bold; color: #8a5700;"
                        )
                    return
                self.no_buyable_since = None
                x, y, width, height = get_button.bounds
                point = (x + width // 2, y + height // 2)
                action_kind = "get"

            if action_offer is None:
                self._cancel_step_action(
                    "Click aborted: the verified target is no longer available."
                )
                return
            self.set_input_diagnostic(
                f"Attempting {action_kind} click for {action_offer.name} "
                f"at captured-frame point {point}; selected Raid HWND={handle}."
            )
            if point is None:
                raise RuntimeError("The verified target click point is missing.")
            click_arguments = (
                handle,
                (self.analysis.image_width, self.analysis.image_height),
                point,
            )
            if action_kind == "close":
                screen_point = click_window_client_point(
                    *click_arguments,
                    allow_top_header=True,
                    physical_mouse=True,
                )
            else:
                screen_point = click_window_client_point(*click_arguments)
        except WindowClickError as error:
            self.step_action_in_progress = False
            self.purchase_flow_active = False
            if self.auto_buy_active:
                self.stop_auto_buy(stop_vision=True)
            self.step_click_checkbox.setEnabled(
                self.window_capture is not None
                and self.selected_raid_handle() is not None
            )
            self.analysis = None
            self.is_market_page = None
            self.update_market_summary(None)
            self.set_input_diagnostic(
                f"Target input was not sent. {error}", error=True
            )
            self.status.setText(
                f"Click not confirmed: {error}. Auto-buy is stopped; "
                "a fresh scan is required before retrying."
            )
            self.refresh_step_click_controls()
            return
        except (RuntimeError, ValueError) as error:
            self.step_action_in_progress = False
            self.purchase_flow_active = False
            if self.auto_buy_active:
                self.stop_auto_buy(stop_vision=True)
            self.step_click_checkbox.setEnabled(
                self.window_capture is not None
                and self.selected_raid_handle() is not None
            )
            self.analysis = None
            self.is_market_page = None
            self.update_market_summary(None)
            self.set_input_diagnostic(
                f"Target input was not sent because of an unexpected state: "
                f"{error}",
                error=True,
            )
            self.status.setText(
                f"Click not confirmed due to an unexpected state: {error}. "
                "Auto-buy is stopped; a fresh scan is required before retrying."
            )
            self.refresh_step_click_controls()
            return
        self.step_action_in_progress = False
        self.step_click_checkbox.setEnabled(
            self.window_capture is not None
            and self.selected_raid_handle() is not None
        )

        if action_kind == "offer" and action_offer is not None:
            self.pending_offer = action_offer
            self.pending_card_key = action_card_key
            self.status.setText(
                f"Mouse messages posted to {action_offer.name}. Waiting for "
                "the matching detail or shard confirmation page."
            )
        elif action_kind == "get" and action_offer is not None:
            self.pending_offer = None
            self.pending_card_key = None
            self.last_get_offer = action_offer
            self.last_get_card_key = action_card_key
            self.awaiting_market_return = True
            self.champion_close_attempt_count = 0
            self.status.setText(
                f"Mouse messages posted for {action_offer.name}'s Get button. "
                + (
                    "Waiting to click the verified champion close button."
                    if action_offer.name.casefold()
                    not in {"mystery shard", "ancient shard"}
                    else "Waiting for the Market offer to update."
                )
            )
        elif action_kind == "close":
            self.champion_close_attempt_count += 1
            self.status.setText(
                f"Champion close click #{self.champion_close_attempt_count} "
                f"posted for {action_offer.name}. "
                "Waiting for the Market and Purchased confirmation."
            )

        if action_kind == "close":
            self.set_input_diagnostic(
                f"Champion close click #{self.champion_close_attempt_count}: "
                f"Windows verified cursor screen point {screen_point}, then "
                f"sent a physical left-button press/release at captured point "
                f"{point}. The next scan will verify whether the screen closed."
            )
        elif action_kind == "get":
            self.set_input_diagnostic(
                f"Get click sent for {action_offer.name} at captured point "
                f"{point}, screen point {screen_point}. No champion-close click "
                "has been sent yet; waiting to verify the detail screen."
            )
        else:
            self.set_input_diagnostic(
                f"Windows verified the cursor at screen point {screen_point}, "
                f"then queued 50 ms mouse-button messages to Raid's client for "
                f"{action_offer.name} (captured point {point}). This does not "
                "confirm Raid processed them."
            )
        self.refresh_step_click_controls()

    def _wait_for_purchase_update(self, message: str | None = None) -> None:
        self.step_action_in_progress = False
        self.status.setText(
            message
            or "Waiting for the selected offer to return to the Market and "
            "show Purchased. No additional action will be sent until verified."
        )
        self.refresh_step_click_controls()

    def is_verified_target_confirmation(self) -> bool:
        return (
            self.analysis is not None
            and self.pending_offer is not None
            and verified_get_button(self.analysis, self.pending_offer) is not None
        )

    def open_image(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self,
            "Open market screenshot",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp)",
        )
        if not filename:
            return

        pixmap = QPixmap(filename)
        if pixmap.isNull():
            QMessageBox.warning(self, "Open failed", "The image could not be read.")
            return

        self.source_pixmap = pixmap
        self.image_path = Path(filename)
        self.current_frame = cv2.imread(filename)
        if self.current_frame is None:
            QMessageBox.warning(self, "Open failed", "The image could not be read.")
            return
        if self.auto_buy_active:
            self.stop_auto_buy(stop_vision=True)
        self.invalidate_analysis_requests()
        self.set_step_clicks_enabled(False)
        self.step_click_checkbox.setEnabled(False)
        self.capture_timer.stop()
        self.market_scan_timer.stop()
        if self.window_capture is not None:
            self.window_capture.stop()
            self.window_capture = None
        self.stop_view_button.setEnabled(False)
        self.start_view_button.setEnabled(True)
        self.window_selector.setEnabled(True)
        self.refresh_windows_button.setEnabled(True)
        self.analysis = None
        self.is_market_page = None
        self.results.setRowCount(0)
        self.analyze_button.setEnabled(True)
        self.update_market_summary(None)
        self.render_preview()
        self.status.setText(
            f"Loaded {self.image_path.name}. Auto-buy is available only in live Raid view."
        )

    def refresh_windows(self) -> None:
        current_handle = self.window_selector.currentData()
        try:
            windows = list_visible_windows()
        except win32gui.error as error:
            self.status.setText(f"Could not list windows: {error}")
            return

        self.window_selector.clear()
        for window in windows:
            self.window_selector.addItem(window.title, window.handle)

        preferred_handle = preferred_window_handle(windows, current_handle)
        if preferred_handle is None:
            self.window_selector.setCurrentIndex(-1)
        else:
            index = self.window_selector.findData(preferred_handle)
            self.window_selector.setCurrentIndex(index)

        if self.window_selector.count() == 0:
            self.status.setText("No visible windows found.")
        elif preferred_handle is None:
            self.status.setText(
                "Raid: Shadow Legends was not found. Choose a window to inspect."
            )
        elif preferred_handle != current_handle:
            self.status.setText(
                "Raid: Shadow Legends selected automatically. Choose another "
                "window to inspect if needed."
            )
        else:
            self.status.setText(
                f"Selected {self.window_selector.currentText()}. Choose another "
                "window to inspect if needed."
            )
        self.auto_buy_button.setEnabled(self.selected_raid_handle() is not None)

    def start_viewing(self) -> None:
        handle = self.window_selector.currentData()
        if handle is None:
            self.status.setText("Select a visible window first.")
            return

        try:
            self.window_capture = WindowCapture(int(handle))
        except (ImportError, OSError, RuntimeError) as error:
            self.window_capture = None
            self.status.setText(f"Could not start window capture: {error}")
            return

        self.invalidate_analysis_requests()
        self.set_step_clicks_enabled(False)
        self.step_click_checkbox.setEnabled(self.selected_raid_handle() is not None)
        self.image_path = None
        self.analysis = None
        self.is_market_page = None
        self.results.setRowCount(0)
        self.current_frame = None
        self.update_market_summary(None)
        self.preview.setText("Waiting for the selected window...")
        self.analyze_button.setEnabled(False)
        self.start_view_button.setEnabled(False)
        self.stop_view_button.setEnabled(True)
        self.window_selector.setEnabled(False)
        self.refresh_windows_button.setEnabled(False)
        self.capture_timer.start()
        self.market_scan_timer.setInterval(
            AUTO_BUY_SCAN_INTERVAL_MS
            if self.auto_buy_active
            else PASSIVE_SCAN_INTERVAL_MS
        )
        self.market_scan_timer.start()
        self.update_live_frame()

    def stop_viewing(self) -> None:
        if self.auto_buy_active:
            self.stop_auto_buy()
        self.invalidate_analysis_requests()
        self.set_step_clicks_enabled(False)
        self.step_click_checkbox.setEnabled(False)
        self.capture_timer.stop()
        self.market_scan_timer.stop()
        self.refresh_countdown_timer.stop()
        self.start_view_button.setEnabled(self.window_selector.count() > 0)
        self.stop_view_button.setEnabled(False)
        self.window_selector.setEnabled(True)
        self.refresh_windows_button.setEnabled(True)
        if self.window_capture is not None:
            self.window_capture.stop()
            self.window_capture = None
        self.status.setText("Live viewing and auto-buy are stopped.")

    def update_live_frame(self) -> None:
        if self.waiting_for_no_buyable:
            return
        if self.window_capture is None:
            self.stop_viewing()
            return

        try:
            frame = self.window_capture.latest_frame()
        except RuntimeError as error:
            self.capture_timer.stop()
            self.market_scan_timer.stop()
            if self.auto_buy_active:
                self.stop_auto_buy(stop_vision=True)
            self.invalidate_analysis_requests()
            self.window_capture.stop()
            self.window_capture = None
            self.start_view_button.setEnabled(True)
            self.stop_view_button.setEnabled(False)
            self.window_selector.setEnabled(True)
            self.refresh_windows_button.setEnabled(True)
            self.analyze_button.setEnabled(False)
            self.set_step_clicks_enabled(False)
            self.step_click_checkbox.setEnabled(False)
            self.is_market_page = False
            self.update_market_summary(None)
            self.render_preview()
            self.status.setText(f"Live capture stopped: {error}")
            return

        if frame is None:
            message = (
                f"Waiting for Windows Graphics Capture to provide a frame from "
                f"{self.window_selector.currentText()}..."
            )
            if not self.auto_buy_active and self.status.text() != message:
                self.status.setText(message)
            return

        self.current_frame = frame
        self.image_path = None
        self.analyze_button.setEnabled(not self.analysis_in_flight)
        self.source_pixmap = self.pixmap_from_bgr(frame)
        self.render_preview()
        if self.is_verified_target_confirmation():
            page_status = "Selected target confirmation verified."
        elif self.pending_offer is not None or self.awaiting_market_return:
            page_status = "Selected action not verified — interaction locked."
        elif self.is_market_page is True:
            page_status = "Market verified."
        elif self.is_market_page is False:
            page_status = "NOT MARKET — interaction locked."
        else:
            page_status = "Market page not verified yet."
        message = (
            f"Viewing {self.window_selector.currentText()} "
            f"({frame.shape[1]}×{frame.shape[0]}). {page_status}"
        )
        if self.status.text() != message:
            self.status.setText(message)

    def analyze(self) -> None:
        if self.current_frame is None:
            return

        self.scan_current_frame()

    def scan_current_frame(self) -> None:
        if (
            self.waiting_for_no_buyable
            or self.current_frame is None
            or self.analysis_in_flight
        ):
            return

        self._request_analysis(self.current_frame)

    def populate_results(self, analysis: MarketAnalysis) -> None:
        if self.pending_offer is not None:
            verification_status = (
                "GET VERIFIED"
                if verified_get_button(analysis, self.pending_offer) is not None
                else "VERIFYING"
            )
            displayed_offers = ((self.pending_offer, verification_status),)
        elif analysis.is_market_page:
            displayed_offers = tuple(
                (offer, offer.classification)
                for offer in analysis.offers
            )
        else:
            displayed_offers = ()

        self.results.setRowCount(len(displayed_offers))
        for row, (offer, status) in enumerate(displayed_offers):
            values = (
                offer.name,
                offer.rarity
                or (
                    "No tag (shard)"
                    if offer.name.casefold() == "mystery shard"
                    else "Tag not read"
                ),
                offer.cost or "Purchased",
                status,
                f"{offer.confidence:.0%}",
            )
            for column, value in enumerate(values):
                self.results.setItem(row, column, QTableWidgetItem(value))

    def update_market_summary(self, analysis: MarketAnalysis | None) -> None:
        if analysis is None:
            page_text = (
                "Page: NOT MARKET - LOCKED"
                if self.is_market_page is False
                else "Page: NOT VERIFIED"
            )
            self.page_label.setText(page_text)
            self.silver_label.setText("Silver: —")
            self.refresh_timer_label.setText("Refreshes in: —")
            self.page_label.setStyleSheet("font-weight: bold; color: #a33;")
            return

        verified_confirmation = self.is_verified_target_confirmation()
        if verified_confirmation:
            page_text, color = "TARGET GET VERIFIED", "#188a42"
        elif self.pending_offer is not None:
            page_text, color = "VERIFYING TARGET SCREEN", "#8a5700"
        elif self.awaiting_market_return:
            is_champion = (
                self.last_get_offer is not None
                and self.last_get_offer.name.casefold()
                not in {"mystery shard", "ancient shard"}
            )
            if is_champion and self.last_get_offer is not None:
                close_button, _ = verify_champion_detail_screen(
                    analysis, self.last_get_offer
                )
                page_text, color = (
                    ("CHAMPION CLOSE VERIFIED", "#188a42")
                    if close_button is not None
                    else ("CHAMPION CLOSE NOT VERIFIED", "#a33")
                )
            else:
                page_text, color = "WAITING FOR MARKET UPDATE", "#8a5700"
        elif analysis.is_market_page:
            page_text, color = "MARKET ACTIVE", "#188a42"
        else:
            page_text, color = "NOT MARKET - LOCKED", "#c00000"
        self.page_label.setText(f"Page: {page_text}")
        self.page_label.setStyleSheet(f"font-weight: bold; color: {color};")
        self.silver_label.setText(
            f"Silver: {analysis.silver_balance or 'not detected'}"
        )
        self.refresh_timer_label.setText(
            f"Refreshes in: {analysis.refresh_timer or 'not detected'}"
        )

    def render_preview(self) -> None:
        if self.source_pixmap is None:
            return

        annotated = QPixmap(self.source_pixmap)
        if self.waiting_for_no_buyable:
            grayscale_image = annotated.toImage().convertToFormat(
                QImage.Format.Format_Grayscale8
            )
            annotated = QPixmap.fromImage(
                grayscale_image.convertToFormat(
                    QImage.Format.Format_RGB32
                )
            )
        painter = QPainter(annotated)
        show_market_offers = (
            self.analysis is not None
            and self.analysis.is_market_page
            and self.pending_offer is None
            and not self.awaiting_market_return
        )
        if show_market_offers:
            assert self.analysis is not None
            for offer in self.analysis.offers:
                banner = QRect(
                    *offer_card_banner_bounds(
                        offer, annotated.width(), annotated.height()
                    )
                )
                color = (
                    QColor("#00f060")
                    if offer.classification == "VALID TARGET"
                    else QColor("#ff3030")
                )
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(0, 0, 0, 175))
                painter.drawRoundedRect(banner, 5, 5)
                painter.setFont(
                    QFont(
                        "Segoe UI",
                        max(16, int(annotated.height() * 0.034)),
                        QFont.Weight.Bold,
                    )
                )
                painter.setPen(QPen(color, 2))
                painter.drawText(
                    banner,
                    Qt.AlignmentFlag.AlignCenter,
                    "VALID"
                    if offer.classification == "VALID TARGET"
                    else "EXCLUDED",
                )

        verified_confirmation = self.is_verified_target_confirmation()
        action_locked = (
            self.pending_offer is not None or self.awaiting_market_return
        ) and not verified_confirmation
        banner_height = max(44, annotated.height() // 12)
        banner_bounds = QRect(
            0,
            max(0, annotated.height() - banner_height),
            annotated.width(),
            banner_height,
        )
        if verified_confirmation:
            painter.fillRect(banner_bounds, QColor(0, 0, 0, 180))
            painter.setFont(
                QFont("Segoe UI", max(14, annotated.height() // 36), QFont.Weight.Bold)
            )
            painter.setPen(QPen(QColor("#00f060"), max(2, annotated.height() // 250)))
            painter.drawText(
                banner_bounds,
                Qt.AlignmentFlag.AlignCenter,
                "TARGET VERIFIED — GET CLICK ARMED",
            )
        elif action_locked:
            painter.fillRect(banner_bounds, QColor(0, 0, 0, 180))
            painter.setFont(
                QFont("Segoe UI", max(14, annotated.height() // 36), QFont.Weight.Bold)
            )
            painter.setPen(QPen(QColor("#a05a00"), max(2, annotated.height() // 250)))
            painter.drawText(
                banner_bounds,
                Qt.AlignmentFlag.AlignCenter,
                "VERIFYING TARGET — CLICKS LOCKED",
            )
        elif (
            self.is_market_page is not True or action_locked
        ):
            width = annotated.width()
            height = annotated.height()
            painter.setPen(
                QPen(
                    QColor(220, 0, 0, 210),
                    max(8, min(width, height) // 35),
                    Qt.PenStyle.SolidLine,
                    Qt.PenCapStyle.RoundCap,
                )
            )
            painter.drawLine(
                int(width * 0.06),
                int(height * 0.06),
                int(width * 0.94),
                int(height * 0.94),
            )
            painter.drawLine(
                int(width * 0.94),
                int(height * 0.06),
                int(width * 0.06),
                int(height * 0.94),
            )
            painter.setFont(
                QFont("Segoe UI", max(18, height // 22), QFont.Weight.Bold)
            )
            painter.setPen(QPen(QColor("#b00000"), max(2, height // 250)))
            painter.drawText(
                annotated.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "NOT MARKET - INTERACTION LOCKED",
            )
        state_text = self.current_state_text()
        state_font = QFont("Segoe UI", max(10, annotated.height() // 72))
        painter.setFont(state_font)
        metrics = painter.fontMetrics()
        badge_width = metrics.horizontalAdvance(state_text) + 18
        badge_height = metrics.height() + 10
        margin = max(8, annotated.height() // 90)
        badge_x = annotated.width() - badge_width - margin
        badge_y = annotated.height() - badge_height - margin
        if verified_confirmation or action_locked:
            badge_y -= banner_height
        badge = QRect(badge_x, badge_y, badge_width, badge_height)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(15, 23, 42, 220))
        painter.drawRoundedRect(badge, 6, 6)
        state_color = (
            QColor("#ffcf66")
            if self.persistence_warning or self.is_market_page is False
            else QColor("#e6edf5")
        )
        painter.setPen(QPen(state_color))
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, state_text)
        painter.end()
        self.preview.setPixmap(self.scaled_preview(annotated))
        self.preview.setToolTip(self.current_state_tooltip())

    @staticmethod
    def pixmap_from_bgr(image: np.ndarray) -> QPixmap:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width, _ = rgb.shape
        qimage = QImage(
            rgb.data,
            width,
            height,
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        ).copy()
        return QPixmap.fromImage(qimage)

    def scaled_preview(self, pixmap: QPixmap) -> QPixmap:
        return pixmap.scaled(
            self.preview.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )

    def closeEvent(self, event) -> None:
        self.capture_timer.stop()
        self.market_scan_timer.stop()
        self.refresh_countdown_timer.stop()
        self.invalidate_analysis_requests()
        if self.window_capture is not None:
            self.window_capture.stop()
            self.window_capture = None
        self.vision_thread.quit()
        self.vision_thread.wait()
        super().closeEvent(event)


def main() -> int:
    if not is_admin():
        try:
            launch_elevated()
        except OSError as error:
            show_elevation_error(error)
            return 1
        return 0

    application = QApplication(sys.argv)
    window = MarketInspector()
    window.show()
    return application.exec()


if __name__ == "__main__":
    raise SystemExit(main())
