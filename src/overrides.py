"""사람이 직접 고른 최종 팀을 저장하고 적용하는 기능입니다."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


VALID_TEAMS = {"TEAM_A", "TEAM_B"}
OVERRIDE_COLUMNS = ["image_name", "team", "updated_at"]


def load_manual_overrides(override_path: Path) -> dict[str, str]:
    """이전에 저장한 수동 팀 선택을 이미지 이름별로 읽습니다."""

    if not override_path.is_file():
        return {}

    try:
        stored = pd.read_csv(override_path, encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError, pd.errors.ParserError):
        return {}

    if not {"image_name", "team"}.issubset(stored.columns):
        return {}

    valid_rows = stored.loc[stored["team"].isin(VALID_TEAMS)]
    return dict(zip(valid_rows["image_name"], valid_rows["team"], strict=False))


def save_manual_overrides(overrides: dict[str, str], override_path: Path) -> Path:
    """현재의 수동 선택 목록을 CSV로 저장합니다."""

    override_path.parent.mkdir(parents=True, exist_ok=True)
    updated_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [
        {"image_name": image_name, "team": team, "updated_at": updated_at}
        for image_name, team in sorted(overrides.items())
        if team in VALID_TEAMS
    ]
    pd.DataFrame(rows, columns=OVERRIDE_COLUMNS).to_csv(override_path, index=False, encoding="utf-8-sig")
    return override_path


def apply_manual_overrides(frame: pd.DataFrame, overrides: dict[str, str]) -> pd.DataFrame:
    """자동 분류 표에 사람이 고른 최종 팀과 출처 정보를 반영합니다."""

    updated = frame.copy()
    if "auto_team" not in updated.columns:
        updated["auto_team"] = updated["team"]

    updated["team"] = updated["auto_team"]
    updated["manual_override"] = updated["image_name"].isin(overrides)
    updated["classification_source"] = "automatic"

    manual_rows = updated["manual_override"]
    updated.loc[manual_rows, "team"] = updated.loc[manual_rows, "image_name"].map(overrides)
    updated.loc[manual_rows, "classification_source"] = "manual"
    return updated
