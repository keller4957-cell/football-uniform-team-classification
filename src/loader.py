"""입력 이미지 목록을 안전하게 읽는 기능입니다."""

from __future__ import annotations

from pathlib import Path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def find_image_files(image_dir: Path) -> list[Path]:
    """폴더에 실제로 존재하는 이미지 파일을 이름순으로 반환합니다.

    파일 번호가 중간에 비어 있어도 번호를 추측하지 않습니다.
    """

    if not image_dir.is_dir():
        raise FileNotFoundError(f"이미지 폴더를 찾을 수 없습니다: {image_dir}")

    return sorted(
        (
            path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )


def find_video_files(video_dir: Path) -> list[Path]:
    """영상 폴더에 실제로 존재하는 지원 형식의 파일을 이름순으로 반환합니다."""

    if not video_dir.is_dir():
        return []

    return sorted(
        (
            path
            for path in video_dir.iterdir()
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
        ),
        key=lambda path: path.name.lower(),
    )
