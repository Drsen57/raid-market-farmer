import unittest

import cv2
import numpy as np

from market_vision import (
    GREEN_LIST_COMMON_CHAMPIONS,
    GREEN_LIST_UNCOMMON_CHAMPIONS,
    MarketAnalysis,
    MarketOffer,
    TextDetection,
    analyze_image,
    classify_text,
    market_offer_is_purchased,
    market_offer_is_still_unpurchased,
    offer_card_click_point,
    offer_card_position,
    offer_has_confident_market_evidence,
    verified_get_button,
    verify_get_button,
    verify_champion_detail_screen,
)


class FakeOcr:
    def __init__(self, result):
        self.result = result

    def __call__(self, _):
        return self.result, 0.0


class RarityFallbackOcr(FakeOcr):
    def __init__(self, result, rarity="Uncommon", confidence=0.98):
        super().__init__(result)
        self.rarity = rarity
        self.confidence = confidence
        self.calls = 0

    def __call__(self, _):
        self.calls += 1
        if self.calls == 1:
            return self.result, 0.0
        return (
            [
                (
                    [[12, 15], [90, 15], [90, 60], [12, 60]],
                    self.rarity,
                    self.confidence,
                )
            ],
            0.0,
        )


def ocr_entry(text, x, y, width=None, height=20, confidence=0.99):
    width = width or max(16, len(text) * 8)
    scale = 1.5
    x, y, width, height = (value * scale for value in (x, y, width, height))
    return (
        [[x, y], [x + width, y], [x + width, y + height], [x, y + height]],
        text,
        confidence,
    )


class MarketVisionTests(unittest.TestCase):
    def test_only_text_containing_shard_is_classified_as_shard(self):
        self.assertEqual(classify_text("Mystery Shard"), "SHARD TEXT")
        self.assertEqual(classify_text("MysteryShard"), "SHARD TEXT")
        self.assertEqual(classify_text("SHARDS"), "SHARD TEXT")

    def test_artifact_names_are_explicitly_excluded(self):
        excluded_artifacts = (
            "Helmet",
            "Weapon",
            "Gauntlets",
            "Chestplate",
            "Boots",
            "Shield",
        )
        for name in excluded_artifacts:
            with self.subTest(name=name):
                self.assertEqual(classify_text(name), "EXCLUDED ARTIFACT")

    def test_excluded_artifact_takes_precedence_over_shard_text(self):
        self.assertEqual(classify_text("Shield Shard"), "EXCLUDED ARTIFACT")

    def test_artifact_name_must_be_a_separate_word(self):
        self.assertEqual(classify_text("Shieldmaiden"), "REVIEW")

    def test_green_list_champions_are_classified_by_exact_name(self):
        self.assertEqual(classify_text("Deathknight"), "GREEN-LIST CHAMPION")
        self.assertEqual(classify_text("Zephyr Sniper"), "GREEN-LIST CHAMPION")
        self.assertEqual(classify_text("Battle-Sister"), "GREEN-LIST CHAMPION")
        self.assertEqual(
            classify_text("Admonitor (KR-UHF)"),
            "GREEN-LIST CHAMPION",
        )
        self.assertEqual(classify_text("Rare Champion"), "REVIEW")

    def test_green_list_has_expected_common_and_uncommon_roster_sizes(self):
        self.assertEqual(len(GREEN_LIST_COMMON_CHAMPIONS), 19)
        self.assertEqual(len(GREEN_LIST_UNCOMMON_CHAMPIONS), 72)

    def test_every_green_list_name_is_recognized(self):
        for name in GREEN_LIST_COMMON_CHAMPIONS | GREEN_LIST_UNCOMMON_CHAMPIONS:
            with self.subTest(name=name):
                self.assertEqual(classify_text(name), "GREEN-LIST CHAMPION")

    def test_artifact_exclusion_takes_precedence_over_champion_match(self):
        self.assertEqual(classify_text("Shield"), "EXCLUDED ARTIFACT")

    def test_analysis_preserves_bounds_and_confidence(self):
        image = np.zeros((100, 200, 3), dtype=np.uint8)
        ocr = FakeOcr(
            [
                (
                    [[15, 30], [90, 30], [90, 60], [15, 60]],
                    "Mystery Shard",
                    0.97,
                )
            ]
        )

        result = analyze_image(image, ocr)

        self.assertEqual((result.image_width, result.image_height), (200, 100))
        self.assertEqual(len(result.shard_mentions), 1)
        self.assertEqual(result.detections[0].bounds, (10, 20, 50, 20))
        self.assertAlmostEqual(result.detections[0].confidence, 0.97)

    def test_invalid_images_fail_explicitly(self):
        with self.assertRaises(ValueError):
            analyze_image(np.array([]), FakeOcr([]))

    def test_market_page_silver_and_refresh_timer_are_detected(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ocr = FakeOcr(
            [
                ocr_entry("Market", 23, 40, 104),
                ocr_entry("Market", 85, 131, 90),
                ocr_entry("15.92M", 1439, 44),
                ocr_entry("2,812", 1574, 44),
                ocr_entry("Refreshes In", 1604, 104, 111),
                ocr_entry("15m29s", 1625, 130, 90),
                ocr_entry("Refresh Now", 1316, 115, 130),
                ocr_entry("5", 1492, 117),
            ]
        )

        result = analyze_image(image, ocr)

        self.assertTrue(result.is_market_page)
        self.assertEqual(result.silver_balance, "15.92M")
        self.assertEqual(result.refresh_timer, "15m29s")
        self.assertEqual(result.offers, ())

    def test_offer_cost_is_linked_by_card_and_separate_from_purchase_status(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ocr = FakeOcr(
            [
                ocr_entry("Market", 23, 40, 104),
                ocr_entry("Admonitor (KR-UHF)", 309, 204, 140),
                ocr_entry("Uncommon", 399, 245, 80),
                ocr_entry("49,000", 327, 403, 65),
                ocr_entry("Bandit", 1108, 205, 62),
                ocr_entry("Common", 1189, 251, 50),
                ocr_entry("Purchased", 1103, 402, 117),
            ]
        )

        admonitor, bandit = analyze_image(image, ocr).offers

        self.assertEqual(admonitor.cost, "49,000")
        self.assertEqual(admonitor.classification, "VALID TARGET")
        self.assertIsNone(bandit.cost)
        self.assertTrue(bandit.purchased)
        self.assertEqual(bandit.classification, "EXCLUDED")

    def test_lower_row_cost_is_not_assigned_to_top_row_offer(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ocr = FakeOcr(
            [
                ocr_entry("Market", 23, 40, 104),
                ocr_entry("Deathknight", 309, 204, 110),
                ocr_entry("Common", 399, 245, 80),
                ocr_entry("288K", 870, 669, 66),
            ]
        )

        offer = analyze_image(image, ocr).offers[0]

        self.assertIsNone(offer.cost)

    def test_market_page_requires_header_market_not_sidebar_tab(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)

        result = analyze_image(image, FakeOcr([ocr_entry("Market", 85, 131)]))

        self.assertFalse(result.is_market_page)

    def test_champion_requires_matching_common_or_uncommon_rarity(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ocr = FakeOcr(
            [
                ocr_entry("Market", 23, 40, 104),
                ocr_entry("Deathknight", 309, 204, 110),
                ocr_entry("Common", 399, 245, 80),
                ocr_entry("49,000", 327, 403, 65),
                ocr_entry("Bandit", 1108, 205, 62),
                ocr_entry("Epic", 954, 509, 45),
                ocr_entry("49,000", 1103, 402, 65),
            ]
        )

        result = analyze_image(image, ocr)

        deathknight, bandit = result.offers
        self.assertEqual(deathknight.rarity, "Common")
        self.assertEqual(deathknight.classification, "VALID TARGET")
        self.assertIsNone(bandit.rarity)
        self.assertEqual(bandit.classification, "EXCLUDED")

    def test_dimmed_champion_rarity_is_retried_with_enhanced_card_crop(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ocr = RarityFallbackOcr(
            [
                ocr_entry("Market", 23, 40, 104),
                ocr_entry("Saurus", 331, 470, 66),
                ocr_entry("Outrider", 585, 470, 75),
                ocr_entry("49,000", 327, 667, 65),
                ocr_entry("49,000", 590, 671, 65),
            ]
        )

        offers = analyze_image(image, ocr).offers

        self.assertEqual([offer.rarity for offer in offers], ["Uncommon", "Uncommon"])
        self.assertEqual(
            [offer.classification for offer in offers],
            ["VALID TARGET", "VALID TARGET"],
        )
        self.assertEqual(ocr.calls, 3)

    def test_enhanced_rarity_crop_does_not_promote_unreadable_text(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ocr = RarityFallbackOcr(
            [
                ocr_entry("Market", 23, 40, 104),
                ocr_entry("Saurus", 331, 470, 66),
            ],
            rarity="Uncomm0n",
        )

        offer = analyze_image(image, ocr).offers[0]

        self.assertIsNone(offer.rarity)
        self.assertEqual(offer.classification, "EXCLUDED")

    def test_low_confidence_rarity_crop_remains_unverified(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ocr = RarityFallbackOcr(
            [
                ocr_entry("Market", 23, 40, 104),
                ocr_entry("Saurus", 331, 470, 66),
            ],
            confidence=0.74,
        )

        offer = analyze_image(image, ocr).offers[0]

        self.assertIsNone(offer.rarity)
        self.assertEqual(offer.classification, "EXCLUDED")

    def test_uncommon_champion_and_purchased_state_are_linked_by_card(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ocr = FakeOcr(
            [
                ocr_entry("Market", 23, 40, 104),
                ocr_entry("Incubus", 1360, 207, 73),
                ocr_entry("Uncommon", 1417, 250, 91),
                ocr_entry("Purchased", 1360, 402, 117),
            ]
        )

        offer = analyze_image(image, ocr).offers[0]

        self.assertEqual(offer.rarity, "Uncommon")
        self.assertTrue(offer.purchased)
        self.assertEqual(offer.classification, "EXCLUDED")

    def test_only_untagged_mystery_shard_is_eligible_shard(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ocr = FakeOcr(
            [
                ocr_entry("Market", 23, 40, 104),
                ocr_entry("Mystery Shard", 1332, 469, 129),
                ocr_entry("5,000", 1360, 667, 70),
            ]
        )

        offer = analyze_image(image, ocr).offers[0]

        self.assertIsNone(offer.rarity)
        self.assertEqual(offer.name, "Mystery Shard")
        self.assertEqual(offer.classification, "VALID TARGET")

    def test_compact_mystery_shard_ocr_uses_canonical_name_and_untagged_rarity(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        offer = analyze_image(
            image,
            FakeOcr(
                [
                    ocr_entry("Market", 23, 40, 104),
                    ocr_entry("MysteryShard", 1332, 469, 129),
                    ocr_entry("5,000", 1360, 667, 70),
                ]
            ),
        ).offers[0]

        self.assertEqual(offer.name, "Mystery Shard")
        self.assertIsNone(offer.rarity)
        self.assertEqual(offer.classification, "VALID TARGET")

    def test_only_ancient_shard_at_exactly_200k_is_k_cost_exception(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        offers = analyze_image(
            image,
            FakeOcr(
                [
                    ocr_entry("Market", 23, 40, 104),
                    ocr_entry("Ancient Shard", 1332, 469, 129),
                    ocr_entry("200K", 1360, 667, 70),
                ]
            ),
        ).offers

        self.assertEqual(len(offers), 1)
        self.assertEqual(offers[0].classification, "VALID TARGET")

    def test_cost_threshold_and_k_suffix_fail_closed(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        entries = [ocr_entry("Market", 23, 40, 104)]
        costs = ("49,000", "49,001", "49K", "200K")
        for column, cost in enumerate(costs):
            x = int(239 + column * 258)
            entries.extend(
                [
                    ocr_entry("Admonitor", x + 70, 204, 100),
                    ocr_entry("Uncommon", x + 90, 245, 80),
                    ocr_entry(cost, x + 80, 403, 70),
                ]
            )

        offers = analyze_image(image, FakeOcr(entries)).offers

        self.assertEqual(
            [offer.classification for offer in offers],
            ["VALID TARGET", "EXCLUDED", "EXCLUDED", "EXCLUDED"],
        )

    def test_market_card_positions_are_ordered_vertical_then_horizontal(self):
        image_width, image_height = 1793, 729
        offers = (
            MarketOffer("Saurus", "Uncommon", "49,000", "VALID TARGET", 0.99, (331, 470, 66, 30), False),
            MarketOffer("Admonitor", "Uncommon", "49,000", "VALID TARGET", 0.99, (309, 204, 140, 30), False),
            MarketOffer("Bandit", "Common", "49,000", "VALID TARGET", 0.99, (570, 204, 70, 30), False),
        )

        self.assertEqual(
            [
                offer_card_position(offer, image_width, image_height)
                for offer in offers
            ],
            [(0, True), (0, False), (1, False)],
        )
        self.assertEqual(
            offer_card_click_point(offers[1], image_width, image_height),
            (365, 327),
        )
        self.assertEqual(
            offer_card_click_point(offers[0], image_width, image_height),
            (365, 589),
        )

    def test_market_click_requires_confident_name_rarity_and_price(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        detections = [
            ocr_entry("Market", 23, 40, 104),
            ocr_entry("Admonitor", 309, 204, 140),
            ocr_entry("Uncommon", 399, 245, 80),
            ocr_entry("49,000", 327, 403, 65),
        ]
        analysis = analyze_image(image, FakeOcr(detections))
        offer = analysis.offers[0]

        self.assertEqual(offer.classification, "VALID TARGET")
        self.assertTrue(offer_has_confident_market_evidence(analysis, offer))
        self.assertTrue(market_offer_is_still_unpurchased(analysis, offer))
        card_key = offer_card_position(
            offer, analysis.image_width, analysis.image_height
        )
        self.assertFalse(market_offer_is_purchased(analysis, offer, card_key))

        unverified_page_analysis = MarketAnalysis(
            image_width=analysis.image_width,
            image_height=analysis.image_height,
            detections=analysis.detections,
            is_market_page=False,
            silver_balance=None,
            refresh_timer=None,
            offers=analysis.offers,
        )
        self.assertTrue(
            offer_has_confident_market_evidence(
                unverified_page_analysis, offer
            )
        )

        low_confidence_analysis = analyze_image(
            image,
            FakeOcr(
                [
                    ocr_entry("Market", 23, 40, 104),
                    ocr_entry("Admonitor", 309, 204, 140),
                    ocr_entry("Uncommon", 399, 245, 80, confidence=0.79),
                    ocr_entry("49,000", 327, 403, 65),
                ]
            ),
        )
        self.assertEqual(low_confidence_analysis.offers[0].classification, "VALID TARGET")
        self.assertFalse(
            offer_has_confident_market_evidence(
                low_confidence_analysis, low_confidence_analysis.offers[0]
            )
        )

        purchased_analysis = analyze_image(
            image,
            FakeOcr(
                [
                    ocr_entry("Market", 23, 40, 104),
                    ocr_entry("Admonitor", 309, 204, 140),
                    ocr_entry("Uncommon", 399, 245, 80),
                    ocr_entry("Purchased", 327, 403, 90),
                ]
            ),
        )
        self.assertFalse(
            market_offer_is_still_unpurchased(purchased_analysis, offer)
        )
        self.assertTrue(
            market_offer_is_purchased(purchased_analysis, offer, card_key)
        )
        self.assertFalse(
            market_offer_is_purchased(
                purchased_analysis, offer, (card_key[0] + 1, card_key[1])
            )
        )

    def test_verified_get_button_requires_matching_offer_details(self):
        offer = MarketOffer(
            "Windtalker", "Uncommon", "49,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        detections = (
            TextDetection("Windtalker (SW-USM)", 0.99, (800, 50, 160, 30), "GREEN-LIST CHAMPION"),
            TextDetection("Uncommon", 0.98, (1400, 150, 90, 20), "RARITY TAG"),
            TextDetection("49,000", 0.99, (250, 640, 100, 25), "REVIEW"),
            TextDetection("Get", 0.99, (380, 650, 50, 25), "REVIEW"),
        )
        analysis = MarketAnalysis(
            1793, 729, detections, False, None, None, ()
        )

        button = verified_get_button(analysis, offer)

        self.assertIsNotNone(button)
        self.assertEqual(button.text, "Get")
        self.assertEqual(
            (
                button.bounds[0] + button.bounds[2] // 2,
                button.bounds[1] + button.bounds[3] // 2,
            ),
            (405, 662),
        )

    def test_get_button_is_rejected_for_wrong_page_item_or_price(self):
        offer = MarketOffer(
            "Windtalker", "Uncommon", "49,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        detections = (
            TextDetection("Outrider", 0.99, (800, 50, 160, 30), "GREEN-LIST CHAMPION"),
            TextDetection("Uncommon", 0.98, (1400, 150, 90, 20), "RARITY TAG"),
            TextDetection("49,001", 0.99, (250, 640, 100, 25), "REVIEW"),
            TextDetection("Get", 0.99, (380, 650, 50, 25), "REVIEW"),
        )
        analysis = MarketAnalysis(
            1793, 729, detections, False, None, None, ()
        )

        self.assertIsNone(verified_get_button(analysis, offer))
        button, reason = verify_get_button(analysis, offer)
        self.assertIsNone(button)
        self.assertIn("champion name Windtalker", reason)

    def test_get_button_requires_exactly_one_visible_get_label(self):
        offer = MarketOffer(
            "Mystery Shard", None, "5,000", "VALID TARGET", 0.99,
            (1332, 469, 129, 30), False
        )
        detections = (
            TextDetection("Mystery Shard", 0.99, (800, 80, 180, 30), "SHARD TEXT"),
            TextDetection("5,000", 0.99, (250, 640, 100, 25), "REVIEW"),
            TextDetection("Get", 0.99, (380, 650, 50, 25), "REVIEW"),
            TextDetection("Get", 0.99, (500, 650, 50, 25), "REVIEW"),
        )
        analysis = MarketAnalysis(
            1793, 729, detections, False, None, None, ()
        )

        self.assertIsNone(verified_get_button(analysis, offer))

    def test_get_button_must_be_near_the_selected_offer_and_cost(self):
        offer = MarketOffer(
            "Windtalker", "Uncommon", "49,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        detections = (
            TextDetection("Windtalker (SW-USM)", 0.99, (800, 50, 160, 30), "GREEN-LIST CHAMPION"),
            TextDetection("Uncommon", 0.98, (1400, 150, 90, 20), "RARITY TAG"),
            TextDetection("49,000", 0.99, (250, 640, 100, 25), "REVIEW"),
            TextDetection("Get", 0.99, (1700, 650, 50, 25), "REVIEW"),
        )
        analysis = MarketAnalysis(
            1793, 729, detections, False, None, None, ()
        )

        self.assertIsNone(verified_get_button(analysis, offer))

    def test_champion_confirmation_can_overlay_market_with_matching_details(self):
        offer = MarketOffer(
            "Windtalker", "Uncommon", "49,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        detections = (
            TextDetection("Market", 0.99, (20, 40, 100, 25), "REVIEW"),
            TextDetection("Windtalker (SW-USM)", 0.99, (800, 50, 160, 30), "GREEN-LIST CHAMPION"),
            TextDetection("Uncommon", 0.98, (1400, 150, 90, 20), "RARITY TAG"),
            TextDetection("49,000", 0.99, (250, 640, 100, 25), "REVIEW"),
            TextDetection("Get", 0.99, (380, 650, 50, 25), "REVIEW"),
        )
        analysis = MarketAnalysis(
            1793, 729, detections, True, None, None, ()
        )

        button = verified_get_button(analysis, offer)

        self.assertIsNotNone(button)
        self.assertEqual(button.text, "Get")

    def test_champion_get_verification_accepts_ocr_title_with_level_suffix(self):
        offer = MarketOffer(
            "Knecht", "Common", "10,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        analysis = MarketAnalysis(
            1792,
            700,
            (
                TextDetection(
                    "Knecht Lvl. 1 ★",
                    0.944,
                    (685, 12, 178, 25),
                    "GREEN-LIST CHAMPION",
                ),
                TextDetection("Common", 0.996, (1352, 66, 82, 24), "RARITY TAG"),
                TextDetection("10,000", 0.966, (126, 613, 82, 26), "REVIEW"),
                TextDetection("Get", 0.995, (128, 640, 46, 29), "REVIEW"),
            ),
            False,
            None,
            None,
            (),
        )

        button, reason = verify_get_button(analysis, offer)

        self.assertIsNotNone(button)
        self.assertIsNone(reason)

    def test_swordsman_confirmation_accepts_level_and_star_title_suffix(self):
        offer = MarketOffer(
            "Swordsman",
            "Common",
            "10,000",
            "VALID TARGET",
            0.99,
            (309, 204, 140, 30),
            False,
        )
        analysis = MarketAnalysis(
            1792,
            700,
            (
                TextDetection(
                    "Swordsman Lvl. 1 ★",
                    0.94,
                    (685, 12, 210, 25),
                    "GREEN-LIST CHAMPION",
                ),
                TextDetection("Common", 0.996, (1352, 66, 82, 24), "RARITY TAG"),
                TextDetection("10,000", 0.966, (126, 613, 82, 26), "REVIEW"),
                TextDetection("Get", 0.995, (128, 640, 46, 29), "REVIEW"),
            ),
            False,
            None,
            None,
            (),
        )

        button, reason = verify_get_button(analysis, offer)

        self.assertIsNotNone(button)
        self.assertIsNone(reason)

    def test_champion_detail_close_requires_selected_title_and_top_right_x(self):
        offer = MarketOffer(
            "Knecht", "Common", "10,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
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

        close_button, reason = verify_champion_detail_screen(analysis, offer)

        self.assertIsNotNone(close_button)
        self.assertEqual(close_button.bounds, (1733, 14, 22, 20))
        self.assertIsNone(reason)

        wrong_champion = MarketAnalysis(
            1792,
            700,
            (
                TextDetection(
                    "Admonitor Lvl.1",
                    0.944,
                    (685, 12, 178, 25),
                    "GREEN-LIST CHAMPION",
                ),
                analysis.detections[1],
            ),
            False,
            None,
            None,
            (),
        )
        close_button, reason = verify_champion_detail_screen(wrong_champion, offer)
        self.assertIsNone(close_button)
        self.assertIn("champion title", reason)

    def test_close_x_crop_recovers_a_missed_top_right_control(self):
        class CloseCropOcr:
            def __init__(self):
                self.calls = 0

            def __call__(self, _image):
                self.calls += 1
                if self.calls == 1:
                    return [ocr_entry("Knecht Lvl.1", 685, 12, 178, 25)], 0.0
                return (
                    [
                        (
                            [[900, 42], [960, 42], [960, 102], [900, 102]],
                            "X",
                            0.60,
                        )
                    ],
                    0.0,
                )

        offer = MarketOffer(
            "Knecht", "Common", "10,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        ocr = CloseCropOcr()
        analysis = analyze_image(
            np.zeros((700, 1792, 3), dtype=np.uint8),
            ocr,
            expected_confirmation_name="Knecht",
        )

        close_button, reason = verify_champion_detail_screen(analysis, offer)

        self.assertEqual(ocr.calls, 2)
        self.assertIsNotNone(close_button)
        self.assertEqual(close_button.bounds, (1733, 14, 20, 20))
        self.assertIsNone(reason)

    def test_gold_close_x_is_detected_when_ocr_misses_the_icon(self):
        class CloseCropOcr:
            def __init__(self):
                self.calls = 0

            def __call__(self, _image):
                self.calls += 1
                if self.calls == 1:
                    return [ocr_entry("Death Hound Lvl. 1", 680, 12, 180, 25)], 0.0
                return [], 0.0

        offer = MarketOffer(
            "Death Hound", "Common", "10,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        gold = (0, 190, 255)
        cv2.line(image, (1728, 28), (1748, 48), gold, 3)
        cv2.line(image, (1748, 28), (1728, 48), gold, 3)

        analysis = analyze_image(
            image,
            CloseCropOcr(),
            expected_confirmation_name="Death Hound",
        )
        close_button, reason = verify_champion_detail_screen(analysis, offer)

        self.assertIsNotNone(close_button)
        self.assertEqual(close_button.classification, "CHAMPION CLOSE VISUAL")
        self.assertLessEqual(close_button.bounds[0], 1738)
        self.assertGreaterEqual(
            close_button.bounds[0] + close_button.bounds[2], 1738
        )
        self.assertIsNone(reason)

    def test_gold_close_x_overrides_misplaced_ocr_detection(self):
        class MisplacedCloseOcr:
            def __init__(self):
                self.calls = 0

            def __call__(self, _image):
                self.calls += 1
                if self.calls == 1:
                    return [ocr_entry("Skullsquire Lvl. 1", 680, 12, 180, 25)], 0.0
                return (
                    [
                        (
                            [[970, 42], [1036, 42], [1036, 108], [970, 108]],
                            "X",
                            0.90,
                        )
                    ],
                    0.0,
                )

        offer = MarketOffer(
            "Skullsquire", "Uncommon", "10,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        gold = (0, 190, 255)
        cv2.line(image, (1728, 38), (1748, 58), gold, 3)
        cv2.line(image, (1748, 38), (1728, 58), gold, 3)

        analysis = analyze_image(
            image,
            MisplacedCloseOcr(),
            expected_confirmation_name="Skullsquire",
        )
        close_button, reason = verify_champion_detail_screen(analysis, offer)

        self.assertIsNotNone(close_button)
        self.assertEqual(close_button.classification, "CHAMPION CLOSE VISUAL")
        center_x = close_button.bounds[0] + close_button.bounds[2] // 2
        center_y = close_button.bounds[1] + close_button.bounds[3] // 2
        self.assertLessEqual(abs(center_x - 1738), 3)
        self.assertLessEqual(abs(center_y - 48), 3)
        self.assertIsNone(reason)

    def test_champion_name_below_top_region_is_still_verified(self):
        offer = MarketOffer(
            "Knecht", "Common", "49,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        analysis = MarketAnalysis(
            1793,
            729,
            (
                TextDetection(
                    "Knecht",
                    0.92,
                    (800, 230, 120, 35),
                    "GREEN-LIST CHAMPION",
                ),
                TextDetection("Common", 0.98, (1400, 150, 90, 20), "RARITY TAG"),
                TextDetection("49,000", 0.99, (250, 640, 100, 25), "REVIEW"),
                TextDetection("Get", 0.99, (380, 650, 50, 25), "REVIEW"),
            ),
            False,
            None,
            None,
            (),
        )

        button, reason = verify_get_button(analysis, offer)

        self.assertIsNotNone(button)
        self.assertIsNone(reason)

    def test_confirmation_name_crop_recovers_champion_missed_by_full_frame_ocr(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)

        def polygon(x, y, width, height, scale):
            return [
                [int(x * scale), int(y * scale)],
                [int((x + width) * scale), int(y * scale)],
                [int((x + width) * scale), int((y + height) * scale)],
                [int(x * scale), int((y + height) * scale)],
            ]

        class ConfirmationOcr:
            def __init__(self):
                self.calls = 0
                self.shapes = []

            def __call__(self, image):
                self.calls += 1
                self.shapes.append(image.shape)
                if self.calls == 1:
                    return [
                        (polygon(20, 38, 108, 34, 1.5), "Market", 0.99),
                        (polygon(1400, 150, 90, 20, 1.5), "Common", 0.98),
                        (polygon(250, 640, 100, 25, 1.5), "49,000", 0.99),
                        (polygon(380, 650, 50, 25, 1.5), "Get", 0.99),
                    ], None
                if self.calls == 2:
                    return [
                        (polygon(600, 60, 120, 25, 2), "Knecht", 0.90),
                    ], None
                return [], None

        offer = MarketOffer(
            "Knecht", "Common", "49,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        ocr = ConfirmationOcr()

        analysis = analyze_image(
            image, ocr, expected_confirmation_name="Knecht"
        )

        button, reason = verify_get_button(analysis, offer)
        recovered_names = [
            detection
            for detection in analysis.detections
            if detection.text == "Knecht"
        ]
        self.assertEqual(ocr.calls, 4)
        self.assertLess(ocr.shapes[1][1], ocr.shapes[0][1] * 0.75)
        self.assertEqual(len(recovered_names), 1)
        self.assertIsNotNone(button)
        self.assertIsNone(reason)

    def test_get_button_requires_a_single_matching_silver_amount(self):
        offer = MarketOffer(
            "Windtalker", "Uncommon", "49,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        detections = (
            TextDetection("Windtalker (SW-USM)", 0.99, (800, 50, 160, 30), "GREEN-LIST CHAMPION"),
            TextDetection("Uncommon", 0.98, (1400, 150, 90, 20), "RARITY TAG"),
            TextDetection("49,000", 0.99, (250, 640, 100, 25), "REVIEW"),
            TextDetection("49,000", 0.99, (500, 640, 100, 25), "REVIEW"),
            TextDetection("Get", 0.99, (380, 650, 50, 25), "REVIEW"),
        )
        analysis = MarketAnalysis(
            1793, 729, detections, False, None, None, ()
        )

        self.assertIsNone(verified_get_button(analysis, offer))

    def test_confirmation_requires_name_top_and_rarity_upper_right(self):
        offer = MarketOffer(
            "Windtalker", "Uncommon", "49,000", "VALID TARGET", 0.99,
            (309, 204, 140, 30), False
        )
        bottom_left = (
            TextDetection("49,000", 0.99, (250, 640, 100, 25), "REVIEW"),
            TextDetection("Get", 0.99, (380, 650, 50, 25), "REVIEW"),
        )
        bad_name_position = MarketAnalysis(
            1793, 729,
            (
                TextDetection("Windtalker (SW-USM)", 0.99, (800, 400, 160, 30), "GREEN-LIST CHAMPION"),
                TextDetection("Uncommon", 0.98, (1400, 150, 90, 20), "RARITY TAG"),
                *bottom_left,
            ),
            False, None, None, (),
        )
        bad_rarity_position = MarketAnalysis(
            1793, 729,
            (
                TextDetection("Windtalker (SW-USM)", 0.99, (800, 50, 160, 30), "GREEN-LIST CHAMPION"),
                TextDetection("Uncommon", 0.98, (500, 150, 90, 20), "RARITY TAG"),
                *bottom_left,
            ),
            False, None, None, (),
        )

        self.assertIsNone(verified_get_button(bad_name_position, offer))
        self.assertIsNone(verified_get_button(bad_rarity_position, offer))
        _, name_reason = verify_get_button(bad_name_position, offer)
        _, rarity_reason = verify_get_button(bad_rarity_position, offer)
        self.assertIn("champion name Windtalker", name_reason)
        self.assertIn("Uncommon rarity", rarity_reason)

    def test_shard_confirmation_overlay_can_cover_the_market_page(self):
        offer = MarketOffer(
            "Mystery Shard", None, "5,000", "VALID TARGET", 0.99,
            (1332, 469, 129, 30), False
        )
        detections = (
            TextDetection("Market", 0.99, (20, 38, 108, 34), "REVIEW"),
            TextDetection("MysteryShard", 0.99, (818, 206, 125, 22), "SHARD TEXT"),
            TextDetection("5,000", 0.99, (868, 402, 70, 31), "REVIEW"),
            TextDetection("MYSTERY SHARD", 0.99, (810, 266, 180, 28), "SHARD TEXT"),
            TextDetection("Cancel", 0.99, (660, 494, 95, 24), "REVIEW"),
            TextDetection("5,000", 0.99, (1010, 466, 70, 25), "REVIEW"),
            TextDetection("Get", 0.99, (985, 494, 60, 24), "REVIEW"),
            TextDetection("Mystery Shard", 0.99, (557, 468, 130, 28), "SHARD TEXT"),
            TextDetection("5,000", 0.99, (611, 669, 69, 30), "REVIEW"),
        )
        analysis = MarketAnalysis(
            1793, 729, detections, True, None, None, ()
        )

        button = verified_get_button(analysis, offer)

        self.assertIsNotNone(button)
        self.assertEqual(button.text, "Get")
        self.assertEqual(
            (button.bounds[0] + button.bounds[2] // 2,
             button.bounds[1] + button.bounds[3] // 2),
            (1015, 506),
        )

    def test_shard_confirmation_requires_cancel_button_and_matching_modal_cost(self):
        offer = MarketOffer(
            "Mystery Shard", None, "5,000", "VALID TARGET", 0.99,
            (1332, 469, 129, 30), False
        )
        modal = (
            TextDetection("MYSTERY SHARD", 0.99, (810, 266, 180, 28), "SHARD TEXT"),
            TextDetection("Cancel", 0.99, (660, 494, 95, 24), "REVIEW"),
            TextDetection("5,000", 0.99, (1010, 466, 70, 25), "REVIEW"),
            TextDetection("Get", 0.99, (985, 494, 60, 24), "REVIEW"),
        )
        missing_cancel = MarketAnalysis(
            1793, 729, modal[:1] + modal[2:], True, None, None, ()
        )
        wrong_cost = MarketAnalysis(
            1793,
            729,
            modal[:2]
            + (TextDetection("49,000", 0.99, (1010, 466, 70, 25), "REVIEW"),)
            + modal[3:],
            True,
            None,
            None,
            (),
        )

        self.assertIsNone(verified_get_button(missing_cancel, offer))
        self.assertIsNone(verified_get_button(wrong_cost, offer))

    def test_non_market_ui_labels_never_appear_as_offers(self):
        image = np.zeros((729, 1793, 3), dtype=np.uint8)
        ui_labels = [
            ocr_entry("Market", 23, 40, 104),
            ocr_entry("Clan Shop", 86, 235),
            ocr_entry("Token Trader", 87, 340),
            ocr_entry("Bazaar", 86, 443),
            ocr_entry("Altar of Souls", 87, 547),
            ocr_entry("Refresh Now", 1316, 115),
            ocr_entry("X", 1739, 49),
        ]

        result = analyze_image(image, FakeOcr(ui_labels))

        self.assertEqual(result.offers, ())


if __name__ == "__main__":
    unittest.main()
