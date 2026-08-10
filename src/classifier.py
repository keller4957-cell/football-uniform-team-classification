"""대표 색상을 두 팀으로 묶고, 검토가 필요한 사진을 찾습니다."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .features import extract_uniform_feature
from .loader import find_image_files


@dataclass(frozen=True)
class TeamPalette:
    team: str
    rgb: tuple[int, int, int]
    image_count: int
    average_lightness: float

    @property
    def hex_color(self) -> str:
        return "#{:02X}{:02X}{:02X}".format(*self.rgb)


@dataclass
class AnalysisResult:
    frame: pd.DataFrame
    palettes: list[TeamPalette]
    image_errors: list[str]
    input_count: int


def _to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def build_team_palettes(frame: pd.DataFrame) -> list[TeamPalette]:
    """현재 최종 팀 배정에 맞춰 팀별 대표색과 인원수를 다시 계산합니다."""

    palettes: list[TeamPalette] = []
    for team in ("TEAM_A", "TEAM_B"):
        members = frame.loc[frame["team"] == team]
        mean_rgb = members[["representative_r", "representative_g", "representative_b"]].mean()
        palettes.append(
            TeamPalette(
                team=team,
                rgb=tuple(int(round(value)) for value in mean_rgb),
                image_count=len(members),
                average_lightness=float(members["lab_l"].mean()),
            )
        )
    return palettes


def classify_images(image_dir: Path, review_margin: float = 0.18) -> AnalysisResult:
    """이미지 폴더를 읽어 TEAM_A와 TEAM_B로 나눕니다.

    TEAM_A는 평균적으로 더 어두운 색 묶음으로 고정해, 실행할 때마다
    K-Means의 임시 번호가 바뀌어도 화면의 팀 이름이 흔들리지 않게 합니다.
    """

    image_paths = find_image_files(image_dir)
    rows: list[dict[str, object]] = []
    image_errors: list[str] = []

    for image_path in image_paths:
        try:
            feature = extract_uniform_feature(str(image_path))
        except (OSError, ValueError) as error:
            image_errors.append(f"{image_path.name}: {error}")
            continue

        rows.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path),
                "representative_r": feature.rgb[0],
                "representative_g": feature.rgb[1],
                "representative_b": feature.rgb[2],
                "representative_hex": _to_hex(feature.rgb),
                "lab_l": feature.lab[0],
                "lab_a": feature.lab[1],
                "lab_b": feature.lab[2],
                "selected_pixels": feature.selected_pixels,
                "torso_pixels": feature.torso_pixels,
                "used_fallback": feature.used_fallback,
            }
        )

    if len(rows) < 2:
        raise ValueError("두 팀으로 나누려면 정상적으로 읽힌 이미지가 두 장 이상 필요합니다.")

    frame = pd.DataFrame(rows)
    lab_features = frame[["lab_l", "lab_a", "lab_b"]].to_numpy(dtype=float)
    scaled_features = StandardScaler().fit_transform(lab_features)
    model = KMeans(n_clusters=2, random_state=42, n_init=20)
    raw_labels = model.fit_predict(scaled_features)
    distances = model.transform(scaled_features)

    # 클러스터 번호 대신 평균 밝기 순서를 사용해 팀 이름을 일정하게 만듭니다.
    raw_label_lightness = {
        label: float(frame.loc[raw_labels == label, "lab_l"].mean()) for label in range(2)
    }
    ordered_labels = sorted(raw_label_lightness, key=raw_label_lightness.get)
    team_map = {raw_label: f"TEAM_{chr(ord('A') + order)}" for order, raw_label in enumerate(ordered_labels)}
    frame["team"] = [team_map[label] for label in raw_labels]
    frame["auto_team"] = frame["team"]

    ordered_distances = np.sort(distances, axis=1)
    margins = (ordered_distances[:, 1] - ordered_distances[:, 0]) / (
        ordered_distances[:, 1] + ordered_distances[:, 0] + 1e-9
    )
    frame["confidence"] = np.clip(margins, 0.0, 1.0)
    frame["review_needed"] = frame["confidence"] < review_margin
    frame["manual_override"] = False
    frame["classification_source"] = "automatic"
    palettes = build_team_palettes(frame)

    return AnalysisResult(
        frame=frame.sort_values("image_name").reset_index(drop=True),
        palettes=palettes,
        image_errors=image_errors,
        input_count=len(image_paths),
    )
