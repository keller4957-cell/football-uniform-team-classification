"""경기 영상에서 선수를 추적하고 유니폼 색으로 팀을 표시하는 기능입니다."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable
from uuid import uuid4

import numpy as np
import pandas as pd

from .features import extract_uniform_feature, extract_uniform_feature_from_rgb, rgb_to_hsv
from .loader import IMAGE_EXTENSIONS, find_image_files


MODEL_NAME = "yolo26n.pt"
TRACKER_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "team_bytetrack.yaml"
TRACKING_COLUMNS = [
    "frame_number",
    "time_seconds",
    "track_id",
    "team",
    "team_confidence",
    "detector_confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "representative_hex",
    "observation_state",
    "frames_since_seen",
]
GOALKEEPER_REFERENCE_TEAMS = ("TEAM_A", "TEAM_B")
GOALKEEPER_LABELS = tuple(f"{team}_GK" for team in GOALKEEPER_REFERENCE_TEAMS)
TEAM_DRAW_COLORS = {
    "TEAM_A": (0, 142, 255),
    "TEAM_B": (255, 202, 0),
    "TEAM_A_GK": (0, 142, 255),
    "TEAM_B_GK": (255, 202, 0),
    "GOALKEEPER": (60, 210, 60),
    "UNKNOWN": (150, 150, 150),
}
DISPLAY_TEAM_NAMES = {
    "TEAM_A": "TEAM_A",
    "TEAM_B": "TEAM_B",
    "TEAM_A_GK": "GK",
    "TEAM_B_GK": "GK",
    "GOALKEEPER": "GK",
    "UNKNOWN": "?",
}
TRACKED_LABELS = ("TEAM_A", "TEAM_B", *GOALKEEPER_LABELS, "GOALKEEPER")


class VideoTrackingError(RuntimeError):
    """영상 분석을 시작하거나 완료할 수 없을 때 보여 주는 안내용 오류입니다."""


@dataclass(frozen=True)
class VideoTrackingResult:
    output_video: Path
    output_csv: Path
    total_frames: int
    processed_frames: int
    track_observations: int
    elapsed_seconds: float


def tracking_dependency_message() -> tuple[str, str] | None:
    """필수 영상 라이브러리 상태와 필요한 다음 명령을 반환합니다."""

    try:
        import cv2  # noqa: F401
        from ultralytics import YOLO  # noqa: F401
    except ImportError:
        return (
            "영상 추적 기능에는 추가 도구가 필요합니다.",
            ".\\.venv\\Scripts\\python.exe -m pip install -U ultralytics",
        )
    except OSError:
        return (
            "현재 Python 환경에서는 PyTorch를 실행할 수 없습니다. Windows용 PyTorch는 Python 3.9~3.12 환경이 필요하므로, Python 3.12로 새 가상환경을 만들어 주세요.",
            "py -3.12 -m venv .venv312\n.\\.venv312\\Scripts\\python.exe -m pip install -r requirements.txt",
        )
    return None


def build_team_references(classification_frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """사진 분류 결과에서 TEAM_A/B의 평균 Lab 색상 중심을 만듭니다."""

    required_columns = {"team", "lab_l", "lab_a", "lab_b"}
    if not required_columns.issubset(classification_frame.columns):
        raise VideoTrackingError("사진 팀 분류 결과가 완전하지 않아 영상 팀 기준을 만들 수 없습니다.")

    references: dict[str, np.ndarray] = {}
    for team in ("TEAM_A", "TEAM_B"):
        members = classification_frame.loc[classification_frame["team"] == team]
        if members.empty:
            raise VideoTrackingError(f"{team}에 속한 선수 사진이 없어 영상 팀 기준을 만들 수 없습니다.")
        references[team] = members[["lab_l", "lab_a", "lab_b"]].to_numpy(dtype=float).mean(axis=0)
    return references


def goalkeeper_reference_files(reference_dir: Path, team: str) -> list[Path]:
    """한 팀에 등록된 골키퍼 유니폼 사진 목록을 돌려줍니다."""

    if team not in GOALKEEPER_REFERENCE_TEAMS:
        raise ValueError(f"지원하지 않는 팀입니다: {team}")
    team_dir = reference_dir / team
    return find_image_files(team_dir) if team_dir.is_dir() else []


def save_goalkeeper_reference_uploads(
    team: str,
    uploads: list[tuple[str, bytes]],
    reference_dir: Path,
) -> list[Path]:
    """화면에서 올린 골키퍼 사진을 해당 팀의 기준 사진으로 안전하게 저장합니다."""

    if team not in GOALKEEPER_REFERENCE_TEAMS:
        raise ValueError(f"지원하지 않는 팀입니다: {team}")

    target_dir = reference_dir / team
    target_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for original_name, contents in uploads:
        suffix = Path(original_name).suffix.lower()
        if suffix not in IMAGE_EXTENSIONS:
            continue
        target_path = target_dir / f"{uuid4().hex}{suffix}"
        target_path.write_bytes(contents)
        saved_paths.append(target_path)
    return saved_paths


def build_goalkeeper_references(reference_dir: Path) -> dict[str, np.ndarray]:
    """각 팀에 직접 등록한 골키퍼 사진에서 유니폼 색상 기준을 만듭니다."""

    references: dict[str, np.ndarray] = {}
    for team in GOALKEEPER_REFERENCE_TEAMS:
        features = []
        for image_path in goalkeeper_reference_files(reference_dir, team):
            try:
                features.append(extract_uniform_feature(str(image_path)))
            except (OSError, ValueError):
                continue
        if features:
            references[f"{team}_GK"] = np.asarray([feature.lab for feature in features], dtype=float).mean(axis=0)
    return references


def _is_goalkeeper_green(rgb: tuple[int, int, int]) -> bool:
    """초록 계열 유니폼을 골키퍼로 구분합니다.

    팀 A/B의 대표 색상과 비교하기 전에 적용합니다. 바닥이나 피부 색은 이미
    대표색을 뽑는 과정에서 최대한 제외되므로, 여기서는 채도가 있는 초록색만
    보수적으로 골키퍼로 취급합니다.
    """

    hue, saturation, value = rgb_to_hsv(np.asarray([rgb], dtype=np.uint8))[0]
    return bool(50.0 <= hue <= 175.0 and saturation >= 0.24 and value >= 0.22)


def classify_player_crop(
    rgb_crop: np.ndarray,
    team_references: dict[str, np.ndarray],
    goalkeeper_references: dict[str, np.ndarray] | None = None,
) -> tuple[str, float, str]:
    """한 선수 바운딩 박스의 유니폼 색으로 팀과 구분 정도를 계산합니다."""

    feature = extract_uniform_feature_from_rgb(rgb_crop)
    color_hex = "#{:02X}{:02X}{:02X}".format(*feature.rgb)
    if not goalkeeper_references and _is_goalkeeper_green(feature.rgb):
        return "GOALKEEPER", 0.90, color_hex

    feature_lab = np.asarray(feature.lab, dtype=float)
    all_references = {**team_references, **(goalkeeper_references or {})}
    distances = sorted(
        ((team, float(np.linalg.norm(feature_lab - center))) for team, center in all_references.items()),
        key=lambda item: item[1],
    )
    nearest_team, nearest_distance = distances[0]
    second_distance = distances[1][1]
    confidence = (second_distance - nearest_distance) / (second_distance + nearest_distance + 1e-9)
    return nearest_team, float(np.clip(confidence, 0.0, 1.0)), color_hex


class TeamVoteHistory:
    """프레임마다 흔들릴 수 있는 팀 예측을 최근 기록으로 부드럽게 만듭니다."""

    def __init__(self, window_size: int = 15) -> None:
        self._votes: dict[int, deque[tuple[str, float]]] = defaultdict(lambda: deque(maxlen=window_size))

    def update(self, track_id: int, team: str, confidence: float) -> tuple[str, float]:
        votes = self._votes[track_id]
        votes.append((team, confidence))
        scores = {
            candidate: sum(score for recorded_team, score in votes if recorded_team == candidate)
            for candidate in TRACKED_LABELS
        }
        selected_team = max(scores, key=scores.get)
        total_score = sum(scores.values())
        smoothed_confidence = scores[selected_team] / total_score if total_score else 0.0
        return selected_team, float(smoothed_confidence)


@dataclass(frozen=True)
class TrackMemoryRecord:
    """최근에 보였던 선수의 마지막 위치와 팀 정보를 보관합니다."""

    track_id: int
    box: tuple[int, int, int, int]
    team: str
    team_confidence: float
    detector_confidence: float
    representative_hex: str
    last_seen_frame: int


class OcclusionTrackMemory:
    """잠깐 가려진 선수에게만 마지막 박스를 남겨 주는 짧은 기억장입니다."""

    def __init__(self, hold_frames: int) -> None:
        self.hold_frames = hold_frames
        self._records: dict[int, TrackMemoryRecord] = {}

    def update(
        self,
        track_id: int,
        box: tuple[int, int, int, int],
        team: str,
        team_confidence: float,
        detector_confidence: float,
        representative_hex: str,
        frame_number: int,
    ) -> None:
        self._records[track_id] = TrackMemoryRecord(
            track_id=track_id,
            box=box,
            team=team,
            team_confidence=team_confidence,
            detector_confidence=detector_confidence,
            representative_hex=representative_hex,
            last_seen_frame=frame_number,
        )

    def discard(self, track_id: int) -> None:
        """선수가 경기장 범위 밖으로 나간 경우 이전 박스를 바로 지웁니다."""

        self._records.pop(track_id, None)

    def temporarily_hidden(self, frame_number: int, visible_track_ids: set[int]) -> list[tuple[TrackMemoryRecord, int]]:
        """이번 프레임에 안 보였지만 아직 기억할 선수와 가려진 프레임 수를 돌려줍니다."""

        hidden: list[tuple[TrackMemoryRecord, int]] = []
        expired_track_ids: list[int] = []
        for track_id, record in self._records.items():
            if track_id in visible_track_ids:
                continue
            frames_since_seen = frame_number - record.last_seen_frame
            if 0 < frames_since_seen <= self.hold_frames:
                hidden.append((record, frames_since_seen))
            elif frames_since_seen > self.hold_frames:
                expired_track_ids.append(track_id)
        for track_id in expired_track_ids:
            self._records.pop(track_id, None)
        return hidden


def _clamp_box(box: np.ndarray, frame_width: int, frame_height: int) -> tuple[int, int, int, int] | None:
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    x1 = max(0, min(x1, frame_width - 1))
    y1 = max(0, min(y1, frame_height - 1))
    x2 = max(0, min(x2, frame_width))
    y2 = max(0, min(y2, frame_height))
    if x2 - x1 < 12 or y2 - y1 < 18:
        return None
    return x1, y1, x2, y2


def _is_valid_tracking_polygon(tracking_polygon: tuple[tuple[float, float], ...] | None) -> bool:
    """화면 비율(0~1)로 받은 다각형의 꼭짓점이 올바른 순서인지 확인합니다."""

    if tracking_polygon is None:
        return True
    if not 3 <= len(tracking_polygon) <= 8:
        return False
    if not all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in tracking_polygon):
        return False

    vertex_count = len(tracking_polygon)
    area = abs(
        sum(
            tracking_polygon[index][0] * tracking_polygon[(index + 1) % vertex_count][1]
            - tracking_polygon[(index + 1) % vertex_count][0] * tracking_polygon[index][1]
            for index in range(vertex_count)
        )
    ) / 2
    if area < 0.005:
        return False

    def orientation(first: tuple[float, float], second: tuple[float, float], third: tuple[float, float]) -> float:
        return (second[0] - first[0]) * (third[1] - first[1]) - (second[1] - first[1]) * (third[0] - first[0])

    def segments_cross(
        first: tuple[float, float],
        second: tuple[float, float],
        third: tuple[float, float],
        fourth: tuple[float, float],
    ) -> bool:
        first_side = orientation(first, second, third)
        second_side = orientation(first, second, fourth)
        third_side = orientation(third, fourth, first)
        fourth_side = orientation(third, fourth, second)
        return first_side * second_side < 0 and third_side * fourth_side < 0

    for first_index in range(vertex_count):
        first_end_index = (first_index + 1) % vertex_count
        for second_index in range(first_index + 1, vertex_count):
            second_end_index = (second_index + 1) % vertex_count
            # 이웃한 선은 같은 꼭짓점을 공유하므로 교차 검사에서 제외합니다.
            if first_index in (second_index, second_end_index) or first_end_index in (second_index, second_end_index):
                continue
            if segments_cross(
                tracking_polygon[first_index],
                tracking_polygon[first_end_index],
                tracking_polygon[second_index],
                tracking_polygon[second_end_index],
            ):
                return False
    return True


def _point_is_in_polygon(point_x: float, point_y: float, tracking_polygon: tuple[tuple[float, float], ...]) -> bool:
    """외부 라이브러리 없이 한 점이 다각형 안에 있는지 계산합니다."""

    inside = False
    previous_x, previous_y = tracking_polygon[-1]
    for current_x, current_y in tracking_polygon:
        intersects = (current_y > point_y) != (previous_y > point_y)
        if intersects:
            boundary_x = (previous_x - current_x) * (point_y - current_y) / (previous_y - current_y) + current_x
            if point_x <= boundary_x:
                inside = not inside
        previous_x, previous_y = current_x, current_y
    return inside


def _box_footpoint_is_in_polygon(
    box: tuple[int, int, int, int],
    frame_width: int,
    frame_height: int,
    tracking_polygon: tuple[tuple[float, float], ...] | None,
) -> bool:
    """선수 박스의 발 위치가 지정한 경기장 사각형 안에 있는지 확인합니다."""

    if tracking_polygon is None:
        return True
    return _point_is_in_polygon(
        ((box[0] + box[2]) / 2) / frame_width,
        box[3] / frame_height,
        tracking_polygon,
    )


def _read_video_first_frame_bgr(video_path: Path) -> np.ndarray:
    """영상의 첫 장면을 OpenCV(BGR) 배열로 읽습니다."""

    import cv2

    capture = cv2.VideoCapture(str(video_path))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        raise VideoTrackingError(f"영상의 첫 장면을 읽을 수 없습니다: {video_path.name}")
    return frame


def video_first_frame_rgb(video_path: Path) -> np.ndarray:
    """화면 편집기에 쓸 영상 첫 장면을 RGB 배열로 읽습니다."""

    import cv2

    return cv2.cvtColor(_read_video_first_frame_bgr(video_path), cv2.COLOR_BGR2RGB)


def build_tracking_area_preview(
    video_path: Path,
    tracking_polygon: tuple[tuple[float, float], ...] | None,
) -> np.ndarray:
    """첫 장면에서 실제로 박스를 만들 경기장 영역을 미리 보여 줍니다."""

    import cv2

    frame = _read_video_first_frame_bgr(video_path)

    if tracking_polygon is not None:
        frame_height, frame_width = frame.shape[:2]
        points = np.asarray(
            [(int(x * frame_width), int(y * frame_height)) for x, y in tracking_polygon],
            dtype=np.int32,
        )
        dimmed = (frame.astype(np.float32) * 0.35).astype(np.uint8)
        mask = np.zeros((frame_height, frame_width), dtype=np.uint8)
        cv2.fillPoly(mask, [points], 255)
        frame = np.where(mask[:, :, None] == 255, frame, dimmed)
        cv2.polylines(frame, [points], True, (80, 230, 80), 3)

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _draw_label(
    frame: np.ndarray,
    box: tuple[int, int, int, int],
    track_id: int,
    team: str,
    confidence: float,
    label_size_percent: int,
) -> None:
    """OpenCV 프레임에 추적 박스와 읽기 쉬운 ASCII 라벨을 그립니다."""

    import cv2

    x1, y1, x2, y2 = box
    color = TEAM_DRAW_COLORS.get(team, TEAM_DRAW_COLORS["UNKNOWN"])
    label = f"P{track_id:02d} | {DISPLAY_TEAM_NAMES.get(team, team)} | {confidence:.2f}"
    font_scale = 0.55 * (label_size_percent / 100)
    text_thickness = 1
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_thickness)
    text_top = max(text_height + baseline + 4, y1)
    cv2.rectangle(frame, (x1, text_top - text_height - baseline - 4), (x1 + text_width + 6, text_top), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 3, text_top - baseline - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (20, 20, 20),
        text_thickness,
        cv2.LINE_AA,
    )


def _draw_faded_label(
    frame: np.ndarray,
    record: TrackMemoryRecord,
    label_size_percent: int,
    frames_since_seen: int,
    hold_frames: int,
) -> None:
    """겹침으로 잠시 안 보이는 선수는 시간이 갈수록 옅게 그립니다."""

    import cv2

    start_opacity = 0.48
    end_opacity = 0.16
    progress = min(frames_since_seen / max(hold_frames, 1), 1.0)
    opacity = start_opacity + (end_opacity - start_opacity) * progress
    overlay = frame.copy()
    _draw_label(
        overlay,
        record.box,
        record.track_id,
        record.team,
        record.team_confidence,
        label_size_percent,
    )
    cv2.addWeighted(overlay, opacity, frame, 1.0 - opacity, 0, frame)


def analyze_video(
    video_path: Path,
    team_references: dict[str, np.ndarray],
    output_dir: Path,
    detector_confidence: float = 0.25,
    label_size_percent: int = 40,
    tracking_polygon: tuple[tuple[float, float], ...] | None = None,
    goalkeeper_references: dict[str, np.ndarray] | None = None,
    occlusion_hold_seconds: float = 1.0,
    draw_occluded_boxes: bool = True,
    progress_callback: Callable[[int, int], None] | None = None,
) -> VideoTrackingResult:
    """사람 탐지·추적·팀 분류를 수행하고 라벨 영상과 CSV를 저장합니다."""

    dependency_status = tracking_dependency_message()
    if dependency_status:
        raise VideoTrackingError(dependency_status[0])
    if not 25 <= label_size_percent <= 50:
        raise VideoTrackingError("팀 표시 글자 크기는 25%에서 50% 사이여야 합니다.")
    if not 0.3 <= occlusion_hold_seconds <= 2.0:
        raise VideoTrackingError("가려짐 유지 시간은 0.3초에서 2초 사이여야 합니다.")
    if not _is_valid_tracking_polygon(tracking_polygon):
        raise VideoTrackingError("경기장 추적 범위가 올바르지 않습니다. 꼭짓점 여덟 개가 서로 교차하지 않게 조절해 주세요.")

    import cv2
    from ultralytics import YOLO

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise VideoTrackingError(f"영상을 열 수 없습니다: {video_path.name}")
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 30.0
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    if frame_width <= 0 or frame_height <= 0:
        raise VideoTrackingError("영상의 가로·세로 크기를 읽을 수 없습니다.")

    output_dir.mkdir(parents=True, exist_ok=True)
    output_video = output_dir / f"{video_path.stem}_team_tracking.mp4"
    output_csv = output_dir / f"{video_path.stem}_team_tracking.csv"
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (frame_width, frame_height),
    )
    if not writer.isOpened():
        raise VideoTrackingError("결과 MP4를 만들 수 없습니다. 다른 프로그램에서 같은 결과 파일을 열어 두지 않았는지 확인해 주세요.")

    records: list[dict[str, object]] = []
    vote_history = TeamVoteHistory()
    occlusion_memory = OcclusionTrackMemory(max(1, int(round(fps * occlusion_hold_seconds))))
    processed_frames = 0
    start_time = perf_counter()

    try:
        # 처음 실행할 때 yolo26n.pt 모델 파일이 자동으로 내려받아집니다.
        model = YOLO(MODEL_NAME)
        stream = model.track(
            source=str(video_path),
            stream=True,
            persist=True,
            tracker=str(TRACKER_CONFIG_PATH),
            classes=[0],  # COCO의 person 클래스만 사용합니다.
            conf=detector_confidence,
            imgsz=960,
            verbose=False,
        )
        for frame_number, tracking_result in enumerate(stream):
            frame = tracking_result.orig_img.copy()
            boxes = tracking_result.boxes
            visible_track_ids: set[int] = set()
            if boxes is not None and boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
                coordinates = boxes.xyxy.cpu().numpy()
                detector_scores = boxes.conf.cpu().numpy()

                for track_id, raw_box, detector_score in zip(track_ids, coordinates, detector_scores, strict=False):
                    track_id = int(track_id)
                    box = _clamp_box(raw_box, frame_width, frame_height)
                    if box is None:
                        continue
                    if not _box_footpoint_is_in_polygon(box, frame_width, frame_height, tracking_polygon):
                        occlusion_memory.discard(track_id)
                        continue
                    x1, y1, x2, y2 = box
                    rgb_crop = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
                    try:
                        raw_team, raw_confidence, representative_hex = classify_player_crop(
                            rgb_crop,
                            team_references,
                            goalkeeper_references,
                        )
                    except ValueError:
                        raw_team, raw_confidence, representative_hex = "UNKNOWN", 0.0, "#000000"

                    if raw_team == "UNKNOWN":
                        final_team, final_confidence = raw_team, raw_confidence
                    else:
                        final_team, final_confidence = vote_history.update(track_id, raw_team, raw_confidence)

                    _draw_label(
                        frame,
                        box,
                        track_id,
                        final_team,
                        final_confidence,
                        label_size_percent,
                    )
                    visible_track_ids.add(track_id)
                    occlusion_memory.update(
                        track_id,
                        box,
                        final_team,
                        final_confidence,
                        float(detector_score),
                        representative_hex,
                        frame_number,
                    )
                    records.append(
                        {
                            "frame_number": frame_number,
                            "time_seconds": round(frame_number / fps, 3),
                            "track_id": track_id,
                            "team": final_team,
                            "team_confidence": round(final_confidence, 4),
                            "detector_confidence": round(float(detector_score), 4),
                            "x1": x1,
                            "y1": y1,
                            "x2": x2,
                            "y2": y2,
                            "representative_hex": representative_hex,
                            "observation_state": "visible",
                            "frames_since_seen": 0,
                        }
                    )

            for record, frames_since_seen in occlusion_memory.temporarily_hidden(frame_number, visible_track_ids):
                if not draw_occluded_boxes:
                    continue
                _draw_faded_label(
                    frame,
                    record,
                    label_size_percent,
                    frames_since_seen,
                    occlusion_memory.hold_frames,
                )
                x1, y1, x2, y2 = record.box
                records.append(
                    {
                        "frame_number": frame_number,
                        "time_seconds": round(frame_number / fps, 3),
                        "track_id": record.track_id,
                        "team": record.team,
                        "team_confidence": round(record.team_confidence, 4),
                        "detector_confidence": round(record.detector_confidence, 4),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "representative_hex": record.representative_hex,
                        "observation_state": "occluded_memory",
                        "frames_since_seen": frames_since_seen,
                    }
                )

            writer.write(frame)
            processed_frames += 1
            if progress_callback:
                progress_callback(processed_frames, total_frames)
    except Exception as error:
        raise VideoTrackingError(f"영상 추적 중 문제가 생겼습니다: {error}") from error
    finally:
        writer.release()

    pd.DataFrame(records, columns=TRACKING_COLUMNS).to_csv(output_csv, index=False, encoding="utf-8-sig")
    return VideoTrackingResult(
        output_video=output_video,
        output_csv=output_csv,
        total_frames=total_frames,
        processed_frames=processed_frames,
        track_observations=len(records),
        elapsed_seconds=perf_counter() - start_time,
    )
