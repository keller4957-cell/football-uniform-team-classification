from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from src.classifier import classify_images
from src.exporter import result_csv_bytes
from src.features import rgb_to_lab
from src.loader import find_image_files, find_video_files
from src.overrides import apply_manual_overrides, load_manual_overrides, save_manual_overrides
from src.video_tracking import (
    TeamVoteHistory,
    OcclusionTrackMemory,
    TRACKER_CONFIG_PATH,
    _box_footpoint_is_in_polygon,
    _is_valid_tracking_polygon,
    classify_player_crop,
    build_team_references,
    build_goalkeeper_references,
    save_goalkeeper_reference_uploads,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
IMAGE_DIR = PROJECT_DIR / "data" / "player_images"
VIDEO_DIR = PROJECT_DIR / "data" / "player_videos"


class TeamClassificationPipelineTests(unittest.TestCase):
    def test_input_contains_76_actual_image_files(self) -> None:
        image_files = find_image_files(IMAGE_DIR)

        self.assertEqual(len(image_files), 76)
        self.assertNotIn(IMAGE_DIR / "player_043.jpg", image_files)

    def test_analysis_creates_two_teams_and_csv(self) -> None:
        result = classify_images(IMAGE_DIR)

        self.assertEqual(len(result.frame), 76)
        self.assertEqual(set(result.frame["team"]), {"TEAM_A", "TEAM_B"})
        self.assertTrue(result.frame["confidence"].between(0, 1).all())
        self.assertIn(b"image_name,team", result_csv_bytes(result.frame))

    def test_manual_team_choice_replaces_only_the_final_team(self) -> None:
        result = classify_images(IMAGE_DIR)
        target = result.frame.iloc[0]
        selected_team = "TEAM_B" if target["auto_team"] == "TEAM_A" else "TEAM_A"

        updated = apply_manual_overrides(result.frame, {target["image_name"]: selected_team})
        updated_target = updated.loc[updated["image_name"] == target["image_name"]].iloc[0]

        self.assertEqual(updated_target["auto_team"], target["auto_team"])
        self.assertEqual(updated_target["team"], selected_team)
        self.assertTrue(updated_target["manual_override"])
        self.assertEqual(updated_target["classification_source"], "manual")

    def test_manual_team_choice_is_saved_and_loaded(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            override_path = Path(temporary_directory) / "manual_team_overrides.csv"
            save_manual_overrides({"player_008.jpg": "TEAM_B"}, override_path)

            self.assertEqual(load_manual_overrides(override_path), {"player_008.jpg": "TEAM_B"})

    def test_video_input_and_team_references_are_ready(self) -> None:
        result = classify_images(IMAGE_DIR)
        references = build_team_references(result.frame)
        video_files = find_video_files(VIDEO_DIR)

        self.assertEqual(set(references), {"TEAM_A", "TEAM_B"})
        self.assertEqual(references["TEAM_A"].shape, (3,))
        self.assertEqual([path.name for path in video_files], ["sample_01_match_part1.mp4"])
        self.assertTrue(TRACKER_CONFIG_PATH.is_file())

    def test_track_team_vote_smooths_a_brief_opposite_prediction(self) -> None:
        votes = TeamVoteHistory(window_size=3)
        votes.update(7, "TEAM_A", 0.8)
        team, confidence = votes.update(7, "TEAM_B", 0.2)

        self.assertEqual(team, "TEAM_A")
        self.assertGreater(confidence, 0.5)

    def test_bright_green_uniform_is_labeled_as_goalkeeper(self) -> None:
        bright_green_crop = np.full((40, 24, 3), (35, 210, 75), dtype=np.uint8)
        result = classify_images(IMAGE_DIR)
        references = build_team_references(result.frame)

        team, confidence, representative_hex = classify_player_crop(bright_green_crop, references)

        self.assertEqual(team, "GOALKEEPER")
        self.assertGreaterEqual(confidence, 0.9)
        self.assertTrue(representative_hex.startswith("#"))

    def test_registered_goalkeeper_color_keeps_its_team(self) -> None:
        goalkeeper_rgb = np.asarray([[35, 210, 75]], dtype=np.uint8)
        bright_green_crop = np.full((40, 24, 3), goalkeeper_rgb[0], dtype=np.uint8)
        result = classify_images(IMAGE_DIR)
        references = build_team_references(result.frame)
        goalkeeper_references = {"TEAM_A_GK": rgb_to_lab(goalkeeper_rgb)[0]}

        team, _, _ = classify_player_crop(bright_green_crop, references, goalkeeper_references)

        self.assertEqual(team, "TEAM_A_GK")

    def test_goalkeeper_upload_is_saved_and_becomes_a_color_reference(self) -> None:
        image_bytes = BytesIO()
        Image.fromarray(np.full((40, 24, 3), (35, 210, 75), dtype=np.uint8)).save(image_bytes, format="PNG")

        with TemporaryDirectory() as temporary_directory:
            reference_dir = Path(temporary_directory)
            saved = save_goalkeeper_reference_uploads(
                "TEAM_A",
                [("team_a_goalkeeper.png", image_bytes.getvalue())],
                reference_dir,
            )
            references = build_goalkeeper_references(reference_dir)

        self.assertEqual(len(saved), 1)
        self.assertTrue(saved[0].name.endswith(".png"))
        self.assertIn("TEAM_A_GK", references)

    def test_court_filter_uses_the_player_foot_position(self) -> None:
        court = ((0.2, 0.1), (0.8, 0.1), (0.95, 0.9), (0.05, 0.9))
        octagonal_court = (
            (0.2, 0.1),
            (0.5, 0.08),
            (0.8, 0.1),
            (0.9, 0.5),
            (0.95, 0.9),
            (0.5, 0.92),
            (0.05, 0.9),
            (0.1, 0.5),
        )

        self.assertTrue(_box_footpoint_is_in_polygon((400, 100, 500, 500), 1000, 800, court))
        self.assertFalse(_box_footpoint_is_in_polygon((20, 100, 120, 500), 1000, 800, court))
        self.assertFalse(_box_footpoint_is_in_polygon((400, 650, 500, 740), 1000, 800, court))
        self.assertTrue(_is_valid_tracking_polygon(octagonal_court))
        self.assertFalse(_is_valid_tracking_polygon(((0.1, 0.1), (0.9, 0.9), (0.9, 0.1), (0.1, 0.9))))

    def test_occlusion_memory_keeps_a_recently_hidden_player_only_briefly(self) -> None:
        memory = OcclusionTrackMemory(hold_frames=3)
        memory.update(
            track_id=9,
            box=(100, 120, 180, 300),
            team="TEAM_B",
            team_confidence=0.91,
            detector_confidence=0.88,
            representative_hex="#5682C9",
            frame_number=20,
        )

        hidden = memory.temporarily_hidden(frame_number=21, visible_track_ids=set())

        self.assertEqual(len(hidden), 1)
        self.assertEqual(hidden[0][0].track_id, 9)
        self.assertEqual(hidden[0][1], 1)
        self.assertEqual(memory.temporarily_hidden(frame_number=22, visible_track_ids={9}), [])
        self.assertEqual(memory.temporarily_hidden(frame_number=24, visible_track_ids=set()), [])


if __name__ == "__main__":
    unittest.main()
