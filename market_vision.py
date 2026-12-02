from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

EXCLUDED_ARTIFACTS = frozenset(
    {"helmet", "weapon", "gauntlets", "chestplate", "boots", "shield"}
)
GREEN_LIST_UNCOMMON_CHAMPIONS = frozenset(
    {
        "Admonitor",
        "Archer",
        "Aristocrat",
        "Armiger",
        "Battle Sister",
        "Branchweaver",
        "Brute",
        "Chemist",
        "Commander",
        "Conscript",
        "Crusader",
        "Crusher",
        "Cultist",
        "Dead Crusader",
        "Dervish",
        "Dhampir",
        "Drillmaster",
        "Duelist",
        "Elfguard",
        "Fireblade",
        "Frontline Warrior",
        "Frostskin",
        "Glenspear",
        "Hardscale",
        "Head Taker",
        "Heartpiercer",
        "Herald",
        "Hungerer",
        "Icebound Prospector",
        "Incubus",
        "Infiltrator",
        "Intercessor",
        "Jaeger",
        "Lemure",
        "Line Infantry",
        "Militia",
        "Oldbeard",
        "Outlander",
        "Outlaw Monk",
        "Outrider",
        "Pilgrim",
        "Pit Cur",
        "Pit Fighter",
        "Pitspawn",
        "Redeemer",
        "Ritualist",
        "Sandbow",
        "Satyr",
        "Saurus",
        "Sergeant",
        "Shieldguard",
        "Skellag",
        "Skinner",
        "Skullsquire",
        "Slicer",
        "Sniper",
        "Spiritwalker",
        "Squire",
        "Stalker",
        "Stalwart",
        "Suntribe",
        "Thrasher",
        "Throatcutter",
        "Tracker",
        "Tunnel Steward",
        "Vigilante",
        "Vilespawn",
        "Vulpine",
        "Warchanter",
        "Windtalker",
        "Word Bearer",
        "Zephyr Sniper",
    }
)
GREEN_LIST_COMMON_CHAMPIONS = frozenset(
    {
        "Axeman",
        "Bandit",
        "Bully",
        "Death Hound",
        "Deathknight",
        "Hellhound",
        "Knecht",
        "Lurker",
        "Magekiller",
        "Novitiate",
        "Pikeman",
        "Preacher",
        "Ranger",
        "Sister Militant",
        "Swordsman",
        "Thrall",
        "Troglodyte",
        "Warboy",
        "Yeoman",
    }
)
RARITIES = frozenset({"common", "uncommon", "rare", "epic", "legendary"})
IGNORED_MARKET_UI = frozenset(
    {
        "market",
        "clanshop",
        "tokentrader",
        "bazaar",
        "altarofsouls",
        "refreshnow",
        "5",
        "x",
        "refreshesin",
    }
)


def _normalize_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.casefold())


def _champion_name(text: str) -> str | None:
    without_code = re.sub(r"\s*\(?[A-Z]{2}-[A-Z]{3}\)?\s*$", "", text.strip())
    without_decoration = re.sub(r"[\s★☆✦✧]+$", "", without_code)
    normalized = _normalize_name(without_decoration)
    normalized = re.sub(r"(?:lvl|level)\d+$", "", normalized)
    return next(
        (
            name
            for name in GREEN_LIST_COMMON_CHAMPIONS
            | GREEN_LIST_UNCOMMON_CHAMPIONS
            if _normalize_name(name) == normalized
        ),
        None,
    )


def _display_offer_name(text: str) -> str:
    normalized = _normalize_name(text)
    if normalized == "mysteryshard":
        return "Mystery Shard"
    if normalized == "ancientshard":
        return "Ancient Shard"
    return _champion_name(text) or text


class OcrEngine(Protocol):
    def __call__(self, image: np.ndarray) -> tuple[object, object]: ...


@dataclass(frozen=True)
class TextDetection:
    text: str
    confidence: float
    bounds: tuple[int, int, int, int]
    classification: str


@dataclass(frozen=True)
class MarketOffer:
    name: str
    rarity: str | None
    cost: str | None
    classification: str
    confidence: float
    bounds: tuple[int, int, int, int]
    purchased: bool


@dataclass(frozen=True)
class MarketAnalysis:
    image_width: int
    image_height: int
    detections: tuple[TextDetection, ...]
    is_market_page: bool
    silver_balance: str | None
    refresh_timer: str | None
    offers: tuple[MarketOffer, ...]

    @property
    def shard_mentions(self) -> tuple[TextDetection, ...]:
        return tuple(
            detection
            for detection in self.detections
            if detection.classification == "SHARD TEXT"
        )


def classify_text(text: str) -> str:
    normalized_text = text.casefold()
    if any(
        re.search(rf"\b{re.escape(name)}\b", normalized_text)
        for name in EXCLUDED_ARTIFACTS
    ):
        return "EXCLUDED ARTIFACT"
    if "shard" in normalized_text:
        return "SHARD TEXT"
    if _champion_name(text) is not None:
        return "GREEN-LIST CHAMPION"
    return "REVIEW"


def _column_for(detection: TextDetection, image_width: int) -> int | None:
    grid_left = image_width * 0.132
    grid_right = image_width * 0.996
    if detection.bounds[0] < grid_left or detection.bounds[0] >= grid_right:
        return None
    column_width = (grid_right - grid_left) / 6
    center_x = detection.bounds[0] + detection.bounds[2] / 2
    return min(5, int((center_x - grid_left) / column_width))


def _is_lower_card(detection: TextDetection, image_height: int) -> bool:
    center_y = detection.bounds[1] + detection.bounds[3] / 2
    return center_y >= image_height * 0.60


def _is_card_footer(
    detection: TextDetection, image_height: int, lower_card: bool
) -> bool:
    center_y = detection.bounds[1] + detection.bounds[3] / 2
    if lower_card:
        return image_height * 0.87 <= center_y <= image_height * 0.99
    return image_height * 0.50 <= center_y <= image_height * 0.62


def _is_market_heading(detection: TextDetection, image_width: int, image_height: int) -> bool:
    x, y, _, height = detection.bounds
    return (
        _normalize_name(detection.text) == "market"
        and x < image_width * 0.20
        and y + height / 2 < image_height * 0.12
    )


def _is_timer(text: str) -> bool:
    compact = _normalize_name(text)
    return bool(re.fullmatch(r"(?:\d+h)?\d+m(?:\d+s)?|\d+s", compact))


def _is_offer_cost(text: str) -> bool:
    return bool(
        re.fullmatch(
            r"(?:\d{1,3}(?:,\d{3})+|\d+(?:\.\d+)?[KM])",
            text.strip(),
            re.IGNORECASE,
        )
    )


def _cost_allows_target(
    name: str, cost: str | None, purchased: bool, is_candidate: bool
) -> bool:
    if not is_candidate or purchased or cost is None:
        return False

    normalized_name = _normalize_name(name)
    normalized_cost = cost.strip().upper().replace(",", "").replace(" ", "")
    if normalized_name == "ancientshard":
        return normalized_cost == "200K"
    if normalized_cost.endswith(("K", "M")):
        return False
    if not normalized_cost.isdigit():
        return False
    return int(normalized_cost) <= 49_000


def _market_details(
    detections: list[TextDetection], image_width: int, image_height: int
) -> tuple[bool, str | None, str | None]:
    is_market_page = any(
        _is_market_heading(detection, image_width, image_height)
        for detection in detections
    )

    silver = next(
        (
            detection.text
            for detection in detections
            if re.fullmatch(r"\d+(?:\.\d+)?M", detection.text, re.IGNORECASE)
            and detection.bounds[0] > image_width * 0.65
            and detection.bounds[1] < image_height * 0.12
        ),
        None,
    )

    timer = None
    refresh_heading = next(
        (
            detection
            for detection in detections
            if _normalize_name(detection.text) == "refreshesin"
            and detection.bounds[0] > image_width * 0.75
        ),
        None,
    )
    if refresh_heading is not None:
        heading_y = refresh_heading.bounds[1] + refresh_heading.bounds[3] / 2
        timer = next(
            (
                detection.text
                for detection in detections
                if _is_timer(detection.text)
                and detection.bounds[0] > image_width * 0.75
                and heading_y
                < detection.bounds[1] + detection.bounds[3] / 2
                < image_height * 0.25
            ),
            None,
        )

    return is_market_page, silver, timer


def _has_card_rarity(
    title: TextDetection,
    rarity_detections: list[TextDetection],
    image_width: int,
    image_height: int,
) -> bool:
    column = _column_for(title, image_width)
    title_center_y = title.bounds[1] + title.bounds[3] / 2
    lower_card = _is_lower_card(title, image_height)
    return any(
        _column_for(rarity, image_width) == column
        and _is_lower_card(rarity, image_height) == lower_card
        and 0
        < rarity.bounds[1] + rarity.bounds[3] / 2 - title_center_y
        < image_height * 0.11
        for rarity in rarity_detections
    )


def _recover_champion_rarities(
    image: np.ndarray,
    detections: list[TextDetection],
    ocr: OcrEngine,
) -> list[TextDetection]:
    image_height, image_width = image.shape[:2]
    rarity_detections = [
        detection
        for detection in detections
        if detection.text.casefold().strip() in RARITIES
    ]
    champion_titles = [
        detection
        for detection in detections
        if detection.classification == "GREEN-LIST CHAMPION"
        and _column_for(detection, image_width) is not None
        and image_height * 0.24
        < detection.bounds[1] + detection.bounds[3] / 2
        < image_height * 0.78
    ]

    recovered: list[TextDetection] = []
    grid_left = image_width * 0.132
    grid_right = image_width * 0.996
    column_width = (grid_right - grid_left) / 6
    scale = 3

    for title in champion_titles:
        if _has_card_rarity(title, rarity_detections, image_width, image_height):
            continue

        column = _column_for(title, image_width)
        if column is None:
            continue
        title_center_y = title.bounds[1] + title.bounds[3] / 2
        x1 = max(0, int(grid_left + column * column_width + column_width * 0.48))
        x2 = min(
            image_width,
            int(grid_left + (column + 1) * column_width + column_width * 0.01),
        )
        y1 = max(0, int(title_center_y + image_height * 0.02))
        y2 = min(image_height, int(title_center_y + image_height * 0.105))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue

        gray = (
            crop
            if crop.ndim == 2
            else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        )
        enhanced = cv2.createCLAHE(
            clipLimit=4.0, tileGridSize=(4, 4)
        ).apply(gray)
        enhanced = cv2.resize(
            enhanced,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )
        raw_result, _ = ocr(enhanced)
        for polygon, text, confidence in raw_result or ():
            normalized_rarity = _normalize_name(text)
            if normalized_rarity not in RARITIES or float(confidence) < 0.75:
                continue

            points = np.asarray(polygon, dtype=np.float32) / scale
            if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2:
                continue
            tag_x1 = max(x1, x1 + int(np.floor(points[:, 0].min())))
            tag_y1 = max(y1, y1 + int(np.floor(points[:, 1].min())))
            tag_x2 = min(x2, x1 + int(np.ceil(points[:, 0].max())))
            tag_y2 = min(y2, y1 + int(np.ceil(points[:, 1].max())))
            recovered_detection = TextDetection(
                text=normalized_rarity.title(),
                confidence=float(confidence),
                bounds=(
                    tag_x1,
                    tag_y1,
                    tag_x2 - tag_x1,
                    tag_y2 - tag_y1,
                ),
                classification="RARITY TAG",
            )
            recovered.append(recovered_detection)
            rarity_detections.append(recovered_detection)
            break

    return recovered


def _recover_confirmation_champion_name(
    image: np.ndarray,
    detections: list[TextDetection],
    ocr: OcrEngine,
    expected_name: str | None,
) -> list[TextDetection]:
    if expected_name is None:
        return []

    image_height, image_width = image.shape[:2]
    already_found = any(
        detection.confidence >= 0.80
        and _champion_name(detection.text) == expected_name
        and detection.bounds[1] + detection.bounds[3] / 2
        <= image_height * 0.50
        for detection in detections
    )
    if already_found:
        return []

    recovered: list[TextDetection] = []
    crop_width = int(image_width * 0.50)
    crop_height = int(image_height * 0.55)
    crop_y = 0
    scale = 2
    for crop_x in (
        0,
        int(image_width * 0.25),
        image_width - crop_width,
    ):
        crop_x = max(0, min(crop_x, image_width - crop_width))
        crop = image[crop_y : crop_y + crop_height, crop_x : crop_x + crop_width]
        if crop.size == 0:
            continue

        gray = (
            crop
            if crop.ndim == 2
            else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        )
        enhanced = cv2.createCLAHE(
            clipLimit=4.0, tileGridSize=(4, 4)
        ).apply(gray)
        enhanced = cv2.resize(
            enhanced,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )
        raw_result, _ = ocr(enhanced)
        for polygon, text, confidence in raw_result or ():
            confidence = float(confidence)
            if confidence < 0.65 or _champion_name(text) != expected_name:
                continue
            points = np.asarray(polygon, dtype=np.float32) / scale
            if (
                points.ndim != 2
                or points.shape[0] < 2
                or points.shape[1] != 2
            ):
                continue
            title_x1 = max(crop_x, crop_x + int(np.floor(points[:, 0].min())))
            title_y1 = max(crop_y, crop_y + int(np.floor(points[:, 1].min())))
            title_x2 = min(
                crop_x + crop_width,
                crop_x + int(np.ceil(points[:, 0].max())),
            )
            title_y2 = min(
                crop_y + crop_height,
                crop_y + int(np.ceil(points[:, 1].max())),
            )
            center_x = (title_x1 + title_x2) / 2
            center_y = (title_y1 + title_y2) / 2
            duplicate = any(
                abs(
                    center_x
                    - (existing.bounds[0] + existing.bounds[2] / 2)
                )
                <= image_width * 0.04
                and abs(
                    center_y
                    - (existing.bounds[1] + existing.bounds[3] / 2)
                )
                <= image_height * 0.04
                for existing in recovered
            )
            if not duplicate:
                recovered.append(
                    TextDetection(
                        text=expected_name,
                        confidence=confidence,
                        bounds=(
                            title_x1,
                            title_y1,
                            title_x2 - title_x1,
                            title_y2 - title_y1,
                        ),
                        classification="GREEN-LIST CHAMPION",
                    )
                )
    return recovered


def _recover_champion_close_button(
    image: np.ndarray,
    detections: list[TextDetection],
    ocr: OcrEngine,
    expected_name: str | None,
) -> list[TextDetection]:
    if (
        expected_name is None
        or any(
            _normalize_name(detection.text) in {"get", "cancel"}
            for detection in detections
        )
        or not any(
            detection.confidence >= 0.65
            and _champion_name(detection.text) == expected_name
            and detection.bounds[1] + detection.bounds[3] / 2
            <= image.shape[0] * 0.50
            for detection in detections
        )
    ):
        return []

    image_height, image_width = image.shape[:2]
    if any(
        _normalize_name(detection.text) == "x"
        and detection.confidence >= 0.70
        and detection.bounds[0] + detection.bounds[2] / 2
        >= image_width * 0.90
        and detection.bounds[1] + detection.bounds[3] / 2
        <= image_height * 0.12
        for detection in detections
    ):
        return []

    crop_x = int(image_width * 0.80)
    crop_height = int(image_height * 0.18)
    crop = image[:crop_height, crop_x:]
    if crop.size == 0:
        return []

    gray = crop if crop.ndim == 2 else cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(
        clipLimit=4.0, tileGridSize=(4, 4)
    ).apply(gray)
    scale = 3
    enlarged = cv2.resize(
        enhanced,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )
    raw_result, _ = ocr(enlarged)
    if not isinstance(raw_result, (list, tuple)):
        return []

    recovered: list[TextDetection] = []
    for entry in raw_result:
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            continue
        polygon, text, confidence = entry
        if (
            not isinstance(text, str)
            or text.strip().casefold() not in {"x", "×", "✕", "✖"}
            or not isinstance(confidence, (int, float))
            or float(confidence) < 0.45
        ):
            continue
        points = np.asarray(polygon, dtype=np.float32) / scale
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2:
            continue

        x1 = max(crop_x, crop_x + int(np.floor(points[:, 0].min())))
        y1 = max(0, int(np.floor(points[:, 1].min())))
        x2 = min(image_width, crop_x + int(np.ceil(points[:, 0].max())))
        y2 = min(crop_height, int(np.ceil(points[:, 1].max())))
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        if center_x < image_width * 0.90 or center_y > image_height * 0.12:
            continue
        recovered.append(
            TextDetection(
                text="X",
                confidence=float(confidence),
                bounds=(x1, y1, x2 - x1, y2 - y1),
                classification="CHAMPION CLOSE OCR RETRY",
            )
        )
    visual_detection = _detect_gold_champion_close_button(image)
    return visual_detection or recovered


def _detect_gold_champion_close_button(
    image: np.ndarray,
) -> list[TextDetection]:
    image_height, image_width = image.shape[:2]
    if image.ndim == 2:
        hsv = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV)
    else:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    gold = cv2.inRange(
        hsv,
        np.array((5, 65, 90), dtype=np.uint8),
        np.array((45, 255, 255), dtype=np.uint8),
    )
    roi_left = int(image_width * 0.90)
    roi_top = 0
    roi_bottom = int(image_height * 0.12)
    roi = gold[roi_top:roi_bottom, roi_left:]
    if roi.size == 0:
        return []

    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        roi, connectivity=8
    )
    for label in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[label])
        center_x = roi_left + x + width / 2
        center_y = roi_top + y + height / 2
        aspect_ratio = width / height if height else 0
        if not (
            0.006 <= width / image_width <= 0.04
            and 0.01 <= height / image_height <= 0.065
            and 0.65 <= aspect_ratio <= 1.45
            and area >= image_width * image_height * 0.00012
            and center_x >= image_width * 0.90
            and center_y <= image_height * 0.12
        ):
            continue

        component = (labels[y : y + height, x : x + width] == label).astype(
            np.uint8
        )
        normalized = cv2.resize(
            component, (32, 32), interpolation=cv2.INTER_NEAREST
        )
        rows = np.arange(4, 28)
        diagonal_hits = []
        for reverse in (False, True):
            hits = 0
            for row in rows:
                diagonal_x = (
                    31 - row if reverse else row
                )
                left = max(0, diagonal_x - 2)
                right = min(32, diagonal_x + 3)
                if normalized[row, left:right].any():
                    hits += 1
            diagonal_hits.append(hits / len(rows))
        if min(diagonal_hits) < 0.45:
            continue

        return [
            TextDetection(
                text="X",
                confidence=0.80,
                bounds=(roi_left + x, roi_top + y, width, height),
                classification="CHAMPION CLOSE VISUAL",
            )
        ]
    return []


def _market_offers(
    detections: list[TextDetection], image_width: int, image_height: int
) -> tuple[MarketOffer, ...]:
    card_titles = [
        detection
        for detection in detections
        if detection.classification
        in {"GREEN-LIST CHAMPION", "EXCLUDED ARTIFACT", "SHARD TEXT"}
        and _normalize_name(detection.text) not in IGNORED_MARKET_UI
        and _column_for(detection, image_width) is not None
        and image_height * 0.24
        < detection.bounds[1] + detection.bounds[3] / 2
        < image_height * 0.78
    ]
    rarity_detections = [
        detection
        for detection in detections
        if detection.text.casefold().strip() in RARITIES
    ]
    purchased_detections = [
        detection
        for detection in detections
        if _normalize_name(detection.text) == "purchased"
    ]
    cost_detections = [
        detection for detection in detections if _is_offer_cost(detection.text)
    ]

    offers: list[MarketOffer] = []
    for title in card_titles:
        _, title_y, _, title_height = title.bounds
        column = _column_for(title, image_width)
        title_center_y = title_y + title_height / 2
        title_lower_row = _is_lower_card(title, image_height)
        paired_rarities = [
            rarity
            for rarity in rarity_detections
            if _column_for(rarity, image_width) == column
            and _is_lower_card(rarity, image_height) == title_lower_row
            and 0
            < rarity.bounds[1] + rarity.bounds[3] / 2 - title_center_y
            < image_height * 0.11
        ]
        rarity = (
            min(
                paired_rarities,
                key=lambda item: item.bounds[1] - title_y,
            ).text.title()
            if paired_rarities
            else None
        )
        purchased = any(
            _column_for(item, image_width) == column
            and _is_lower_card(item, image_height) == title_lower_row
            and _is_card_footer(item, image_height, title_lower_row)
            for item in purchased_detections
        )
        paired_costs = [
            item
            for item in cost_detections
            if _column_for(item, image_width) == column
            and _is_lower_card(item, image_height) == title_lower_row
            and _is_card_footer(item, image_height, title_lower_row)
        ]
        cost = paired_costs[0].text if paired_costs else None

        classification = title.classification
        if title.classification == "GREEN-LIST CHAMPION":
            if rarity in {"Common", "Uncommon"}:
                classification = "ELIGIBLE CHAMPION"
            elif rarity is None:
                classification = "REVIEW - RARITY NOT READ"
            else:
                classification = "INELIGIBLE RARITY"
        elif title.classification == "SHARD TEXT":
            if (
                _normalize_name(title.text) in {"mysteryshard", "ancientshard"}
                and rarity is None
            ):
                classification = "ELIGIBLE SHARD"
            else:
                classification = "REVIEW - SHARD TAG"

        candidate = classification in {"ELIGIBLE CHAMPION", "ELIGIBLE SHARD"}
        classification = (
            "VALID TARGET"
            if _cost_allows_target(title.text, cost, purchased, candidate)
            else "EXCLUDED"
        )

        offers.append(
            MarketOffer(
                name=_display_offer_name(title.text),
                rarity=rarity,
                cost=cost,
                classification=classification,
                confidence=title.confidence,
                bounds=title.bounds,
                purchased=purchased,
            )
        )
    return tuple(
        sorted(
            offers,
            key=lambda offer: offer_card_position(
                offer, image_width, image_height
            ),
        )
    )


def offer_card_position(
    offer: MarketOffer, image_width: int, image_height: int
) -> tuple[int, bool]:
    detection = TextDetection(
        text=offer.name,
        confidence=offer.confidence,
        bounds=offer.bounds,
        classification=offer.classification,
    )
    column = _column_for(detection, image_width)
    if column is None:
        raise ValueError(f"Offer is outside the market card grid: {offer.name}")
    return column, _is_lower_card(detection, image_height)


def offer_card_click_point(
    offer: MarketOffer, image_width: int, image_height: int
) -> tuple[int, int]:
    x, y, width, height = offer_card_banner_bounds(
        offer, image_width, image_height
    )
    return x + width // 2, y + height // 2


def offer_card_banner_bounds(
    offer: MarketOffer, image_width: int, image_height: int
) -> tuple[int, int, int, int]:
    column, lower_row = offer_card_position(offer, image_width, image_height)
    grid_left = image_width * 0.132
    card_width = image_width * 0.864 / 6
    row_center_y = image_height * (0.81 if lower_row else 0.45)
    return (
        int(grid_left + column * card_width + card_width * 0.04),
        int(row_center_y - image_height * 0.026),
        int(card_width * 0.92),
        max(30, int(image_height * 0.052)),
    )


def offer_has_confident_market_evidence(
    analysis: MarketAnalysis, offer: MarketOffer
) -> bool:
    if (
        offer.classification != "VALID TARGET"
        or offer.confidence < 0.80
    ):
        return False

    title = next(
        (
            detection
            for detection in analysis.detections
            if detection.bounds == offer.bounds and detection.confidence >= 0.80
        ),
        None,
    )
    if title is None:
        return False

    if not offer_has_confident_cost_evidence(analysis, offer):
        return False

    if offer.rarity is None:
        return True

    return offer_has_confident_rarity_evidence(analysis, offer)


def offer_has_confident_cost_evidence(
    analysis: MarketAnalysis, offer: MarketOffer
) -> bool:
    if offer.cost is None:
        return False

    column, lower_row = offer_card_position(
        offer, analysis.image_width, analysis.image_height
    )
    expected_cost = (offer.cost or "").strip().upper().replace(",", "").replace(" ", "")
    return any(
        detection.confidence >= 0.80
        and _is_offer_cost(detection.text)
        and detection.text.strip().upper().replace(",", "").replace(" ", "")
        == expected_cost
        and _column_for(detection, analysis.image_width) == column
        and _is_lower_card(detection, analysis.image_height) == lower_row
        and _is_card_footer(
            detection, analysis.image_height, lower_row
        )
        for detection in analysis.detections
    )


def offer_has_confident_rarity_evidence(
    analysis: MarketAnalysis, offer: MarketOffer
) -> bool:
    if offer.rarity is None:
        return False
    column, lower_row = offer_card_position(
        offer, analysis.image_width, analysis.image_height
    )
    title_center_y = offer.bounds[1] + offer.bounds[3] / 2
    return any(
        detection.confidence >= 0.80
        and detection.text.casefold().strip() == offer.rarity.casefold()
        and _column_for(detection, analysis.image_width) == column
        and _is_lower_card(detection, analysis.image_height) == lower_row
        and 0
        < detection.bounds[1] + detection.bounds[3] / 2 - title_center_y
        < analysis.image_height * 0.11
        for detection in analysis.detections
    )


def market_offer_is_still_unpurchased(
    analysis: MarketAnalysis, offer: MarketOffer
) -> bool:
    if not analysis.is_market_page:
        return False

    normalized_name = _normalize_name(offer.name)
    matching_titles = [
        detection
        for detection in analysis.detections
        if (
            _champion_name(detection.text) == offer.name
            if normalized_name not in {"mysteryshard", "ancientshard"}
            else _normalize_name(detection.text) == normalized_name
        )
    ]
    for title in matching_titles:
        column = _column_for(title, analysis.image_width)
        lower_row = _is_lower_card(title, analysis.image_height)
        purchased = any(
            _normalize_name(detection.text) == "purchased"
            and detection.confidence >= 0.60
            and _column_for(detection, analysis.image_width) == column
            and _is_lower_card(detection, analysis.image_height) == lower_row
            and _is_card_footer(
                detection, analysis.image_height, lower_row
            )
            for detection in analysis.detections
        )
        if not purchased:
            return True
    return False


def market_offer_is_purchased(
    analysis: MarketAnalysis,
    offer: MarketOffer,
    card_key: tuple[int, bool],
) -> bool:
    if not analysis.is_market_page:
        return False

    normalized_name = _normalize_name(offer.name)
    matching_titles = [
        detection
        for detection in analysis.detections
        if (
            _champion_name(detection.text) == offer.name
            if normalized_name not in {"mysteryshard", "ancientshard"}
            else _normalize_name(detection.text) == normalized_name
        )
        and detection.confidence >= 0.80
        and _column_for(detection, analysis.image_width) == card_key[0]
        and _is_lower_card(detection, analysis.image_height) == card_key[1]
    ]
    if len(matching_titles) != 1:
        return False

    return any(
        _normalize_name(detection.text) == "purchased"
        and detection.confidence >= 0.60
        and _column_for(detection, analysis.image_width) == card_key[0]
        and _is_lower_card(detection, analysis.image_height) == card_key[1]
        and _is_card_footer(
            detection, analysis.image_height, card_key[1]
        )
        for detection in analysis.detections
    )


def verify_champion_detail_screen(
    analysis: MarketAnalysis, offer: MarketOffer
) -> tuple[TextDetection | None, str | None]:
    if _normalize_name(offer.name) in {"mysteryshard", "ancientshard"}:
        return None, "the selected offer is not a champion"

    width = analysis.image_width
    height = analysis.image_height
    title_matches = [
        detection
        for detection in analysis.detections
        if detection.confidence >= 0.80
        and _champion_name(detection.text) == offer.name
        and detection.bounds[1] + detection.bounds[3] / 2 <= height * 0.22
    ]
    if len(title_matches) != 1:
        return None, f"{offer.name}'s champion title was not uniquely verified"

    close_buttons = [
        detection
        for detection in analysis.detections
        if _normalize_name(detection.text) == "x"
        and detection.confidence
        >= (
            0.45
            if detection.classification == "CHAMPION CLOSE OCR RETRY"
            else 0.70
        )
        and detection.bounds[0] + detection.bounds[2] / 2 >= width * 0.90
        and detection.bounds[1] + detection.bounds[3] / 2 <= height * 0.12
    ]
    if len(close_buttons) != 1:
        return None, "the champion screen's top-right close control was not verified"
    return close_buttons[0], None


def verified_get_button(
    analysis: MarketAnalysis, offer: MarketOffer
) -> TextDetection | None:
    button, _ = verify_get_button(analysis, offer)
    return button


def verify_get_button(
    analysis: MarketAnalysis, offer: MarketOffer
) -> tuple[TextDetection | None, str | None]:
    if offer.classification != "VALID TARGET":
        return None, "selected offer is no longer classified as an eligible target"

    normalized_name = _normalize_name(offer.name)
    is_shard = normalized_name in {"mysteryshard", "ancientshard"}
    width = analysis.image_width
    height = analysis.image_height
    expected_cost = (offer.cost or "").strip().upper().replace(",", "").replace(" ", "")

    if is_shard:
        button = _verified_shard_modal_get_button(
            analysis, normalized_name, expected_cost
        )
        return (
            (button, None)
            if button is not None
            else (None, "shard title, cost, Cancel, and Get were not all verified")
        )

    matching_titles = [
        detection
        for detection in analysis.detections
        if detection.confidence >= 0.80
        and detection.bounds[1] + detection.bounds[3] / 2 <= height * 0.50
        and _champion_name(detection.text) == offer.name
    ]
    if not matching_titles:
        normalized_offer_name = _normalize_name(offer.name)
        seen_title_candidates = [
            f"{detection.text!r} ({detection.confidence:.0%})"
            for detection in analysis.detections
            if detection.bounds[1] + detection.bounds[3] / 2 <= height * 0.50
            and normalized_offer_name in _normalize_name(detection.text)
        ]
        return None, (
            f"champion name {offer.name} was not confidently recognized above "
            "the screen midpoint"
            + (
                f"; OCR candidates: {', '.join(seen_title_candidates)}"
                if seen_title_candidates
                else "; no OCR text containing the selected name was found there"
            )
        )
    if len(matching_titles) > 1:
        return None, (
            f"champion name {offer.name} was recognized {len(matching_titles)} "
            "times above the screen midpoint"
        )

    matching_rarities = [
        detection
        for detection in analysis.detections
        if offer.rarity is not None
        and detection.confidence >= 0.80
        and detection.text.casefold().strip() == offer.rarity.casefold()
        and detection.bounds[0] + detection.bounds[2] / 2 >= width * 0.55
        and detection.bounds[1] + detection.bounds[3] / 2 <= height * 0.42
    ]
    if offer.rarity is not None and len(matching_rarities) != 1:
        return None, (
            f"{offer.rarity} rarity was not uniquely recognized in the "
            "upper-right area"
        )

    get_buttons = [
        detection
        for detection in analysis.detections
        if _normalize_name(detection.text) == "get"
        and detection.confidence >= 0.80
        and detection.bounds[0] + detection.bounds[2] / 2 <= width * 0.40
        and detection.bounds[1] + detection.bounds[3] / 2 >= height * 0.65
    ]
    if len(get_buttons) != 1:
        return None, "a unique Get button was not recognized in the lower-left area"

    matching_costs = [
        detection
        for detection in analysis.detections
        if detection.confidence >= 0.80
        and _is_offer_cost(detection.text)
        and detection.text.strip().upper().replace(",", "").replace(" ", "")
        == expected_cost
        and detection.bounds[0] + detection.bounds[2] / 2 <= width * 0.40
        and detection.bounds[1] + detection.bounds[3] / 2 >= height * 0.60
        and any(
            abs(
                detection.bounds[0]
                + detection.bounds[2] / 2
                - get.bounds[0]
                - get.bounds[2] / 2
            )
            <= width * 0.18
            and abs(
                detection.bounds[1]
                + detection.bounds[3] / 2
                - get.bounds[1]
                - get.bounds[3] / 2
            )
            <= height * 0.12
            for get in get_buttons
        )
    ]
    if len(matching_costs) != 1:
        return None, (
            f"the exact offer cost ({offer.cost or 'unknown'}) was not uniquely "
            "recognized beside Get"
        )

    return get_buttons[0], None


def _verified_shard_modal_get_button(
    analysis: MarketAnalysis,
    normalized_name: str,
    expected_cost: str,
) -> TextDetection | None:
    width = analysis.image_width
    height = analysis.image_height

    def center(detection: TextDetection) -> tuple[float, float]:
        x, y, box_width, box_height = detection.bounds
        return x + box_width / 2, y + box_height / 2

    modal_titles = [
        detection
        for detection in analysis.detections
        if detection.confidence >= 0.80
        and _normalize_name(detection.text) == normalized_name
        and width * 0.35 <= center(detection)[0] <= width * 0.65
        and height * 0.32 <= center(detection)[1] <= height * 0.55
    ]
    get_buttons = [
        detection
        for detection in analysis.detections
        if detection.confidence >= 0.80
        and _normalize_name(detection.text) == "get"
        and width * 0.40 <= center(detection)[0] <= width * 0.72
        and height * 0.62 <= center(detection)[1] <= height * 0.80
    ]
    cancel_buttons = [
        detection
        for detection in analysis.detections
        if detection.confidence >= 0.80
        and _normalize_name(detection.text) == "cancel"
        and width * 0.25 <= center(detection)[0] <= width * 0.58
        and height * 0.62 <= center(detection)[1] <= height * 0.80
    ]
    matching_costs = [
        detection
        for detection in analysis.detections
        if detection.confidence >= 0.80
        and _is_offer_cost(detection.text)
        and detection.text.strip().upper().replace(",", "").replace(" ", "")
        == expected_cost
        and width * 0.38 <= center(detection)[0] <= width * 0.72
        and height * 0.60 <= center(detection)[1] <= height * 0.76
        and any(
            abs(center(detection)[0] - center(get)[0]) <= width * 0.10
            and abs(center(detection)[1] - center(get)[1]) <= height * 0.10
            for get in get_buttons
        )
    ]

    if (
        len(modal_titles) != 1
        or len(get_buttons) != 1
        or len(cancel_buttons) != 1
        or len(matching_costs) != 1
    ):
        return None

    return get_buttons[0]


def analyze_image(
    image: np.ndarray,
    ocr: OcrEngine,
    expected_confirmation_name: str | None = None,
) -> MarketAnalysis:
    if image is None or image.ndim not in (2, 3) or image.size == 0:
        raise ValueError("The selected image is empty or invalid.")

    ocr_scale = 1.5
    ocr_image = cv2.resize(
        image,
        None,
        fx=ocr_scale,
        fy=ocr_scale,
        interpolation=cv2.INTER_CUBIC,
    )
    raw_result, _ = ocr(ocr_image)
    detections: list[TextDetection] = []
    for entry in raw_result or ():
        polygon, text, confidence = entry
        if not text or not text.strip():
            continue

        points = np.asarray(polygon, dtype=np.float32) / ocr_scale
        if points.ndim != 2 or points.shape[0] < 2 or points.shape[1] != 2:
            continue

        x1 = max(0, int(np.floor(points[:, 0].min())))
        y1 = max(0, int(np.floor(points[:, 1].min())))
        x2 = min(image.shape[1], int(np.ceil(points[:, 0].max())))
        y2 = min(image.shape[0], int(np.ceil(points[:, 1].max())))
        detections.append(
            TextDetection(
                text=text.strip(),
                confidence=float(confidence),
                bounds=(x1, y1, x2 - x1, y2 - y1),
                classification=classify_text(text),
            )
        )

    image_width = int(image.shape[1])
    image_height = int(image.shape[0])
    detections.extend(
        _recover_confirmation_champion_name(
            image, detections, ocr, expected_confirmation_name
        )
    )
    detections.extend(
        _recover_champion_close_button(
            image, detections, ocr, expected_confirmation_name
        )
    )
    detections.extend(_recover_champion_rarities(image, detections, ocr))
    is_market_page, silver, refresh_timer = _market_details(
        detections, image_width, image_height
    )
    offers = _market_offers(detections, image_width, image_height)

    return MarketAnalysis(
        image_width=image_width,
        image_height=image_height,
        detections=tuple(detections),
        is_market_page=is_market_page,
        silver_balance=silver,
        refresh_timer=refresh_timer,
        offers=offers,
    )
