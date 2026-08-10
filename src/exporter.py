"""분석 결과를 CSV로 만들고 저장하는 기능입니다."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


CSV_COLUMNS = [
    "image_name",
    "team",
    "auto_team",
    "classification_source",
    "manual_override",
    "representative_r",
    "representative_g",
    "representative_b",
    "representative_hex",
    "confidence",
    "review_needed",
    "selected_pixels",
    "torso_pixels",
    "used_fallback",
]


def result_csv_bytes(frame: pd.DataFrame) -> bytes:
    """엑셀에서도 한글이 깨지지 않게 UTF-8 BOM CSV 바이트를 반환합니다."""

    return frame.loc[:, CSV_COLUMNS].to_csv(index=False).encode("utf-8-sig")


def save_result_csv(frame: pd.DataFrame, output_dir: Path) -> Path:
    """가장 최근 분석 결과를 results/team_classification.csv에 저장합니다."""

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "team_classification.csv"
    output_path.write_bytes(result_csv_bytes(frame))
    return output_path
