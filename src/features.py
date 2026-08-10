"""선수 크롭 이미지에서 유니폼의 대표 색상을 찾는 기능입니다."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class UniformFeature:
    """한 선수 이미지에서 얻은 색상 특징입니다."""

    rgb: tuple[int, int, int]
    lab: tuple[float, float, float]
    selected_pixels: int
    torso_pixels: int
    used_fallback: bool


def load_rgb_image(image_path: str) -> np.ndarray:
    """이미지를 RGB 배열로 읽습니다."""

    with Image.open(image_path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def crop_torso(image: np.ndarray) -> np.ndarray:
    """머리와 배경 비중을 줄이기 위해 가운데 몸통 부분을 선택합니다."""

    height, width = image.shape[:2]
    top = int(height * 0.24)
    bottom = max(top + 1, int(height * 0.91))
    left = int(width * 0.18)
    right = max(left + 1, int(width * 0.82))
    return image[top:bottom, left:right]


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """0~255 RGB 배열을 H(도), S, V 배열로 바꿉니다."""

    values = rgb.astype(np.float32) / 255.0
    red, green, blue = values[:, 0], values[:, 1], values[:, 2]
    maximum = values.max(axis=1)
    minimum = values.min(axis=1)
    difference = maximum - minimum

    hue = np.zeros_like(maximum)
    non_gray = difference > 1e-6
    red_max = non_gray & (maximum == red)
    green_max = non_gray & (maximum == green)
    blue_max = non_gray & (maximum == blue)

    hue[red_max] = 60.0 * np.mod((green[red_max] - blue[red_max]) / difference[red_max], 6.0)
    hue[green_max] = 60.0 * ((blue[green_max] - red[green_max]) / difference[green_max] + 2.0)
    hue[blue_max] = 60.0 * ((red[blue_max] - green[blue_max]) / difference[blue_max] + 4.0)
    hue = np.mod(hue, 360.0)

    saturation = np.divide(difference, maximum, out=np.zeros_like(difference), where=maximum > 1e-6)
    return np.column_stack((hue, saturation, maximum))


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """RGB 배열을 색 거리 비교에 좋은 CIE Lab 배열로 바꿉니다."""

    values = rgb.astype(np.float32) / 255.0
    linear = np.where(
        values <= 0.04045,
        values / 12.92,
        ((values + 0.055) / 1.055) ** 2.4,
    )

    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = linear @ matrix.T
    scaled = xyz / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)

    delta = 6.0 / 29.0
    transformed = np.where(
        scaled > delta**3,
        np.cbrt(scaled),
        scaled / (3.0 * delta**2) + 4.0 / 29.0,
    )
    lightness = 116.0 * transformed[:, 1] - 16.0
    a_value = 500.0 * (transformed[:, 0] - transformed[:, 1])
    b_value = 200.0 * (transformed[:, 1] - transformed[:, 2])
    return np.column_stack((lightness, a_value, b_value))


def select_uniform_pixels(torso: np.ndarray) -> tuple[np.ndarray, bool]:
    """바닥·피부·흰 글자 영향을 줄인 유니폼 후보 픽셀을 고릅니다.

    아주 어둡거나 흐린 사진에서도 결과를 내기 위해, 후보가 너무 적으면
    조건을 완화하는 안전한 대체 경로를 사용합니다.
    """

    pixels = torso.reshape(-1, 3)
    hsv = rgb_to_hsv(pixels)
    hue, saturation, value = hsv[:, 0], hsv[:, 1], hsv[:, 2]

    nearly_white = (saturation < 0.12) & (value > 0.78)
    skin = (hue >= 5.0) & (hue <= 45.0) & (saturation > 0.15) & (value > 0.20)
    wooden_floor = (hue >= 20.0) & (hue <= 65.0) & (saturation > 0.10) & (value > 0.25)
    candidate_mask = (
        (saturation >= 0.18)
        & (value >= 0.08)
        & ~nearly_white
        & ~skin
        & ~wooden_floor
    )

    minimum_pixels = max(30, int(len(pixels) * 0.03))
    if int(candidate_mask.sum()) >= minimum_pixels:
        return pixels[candidate_mask], False

    relaxed_mask = (value < 0.93) & ~skin & ~wooden_floor
    if int(relaxed_mask.sum()) >= minimum_pixels:
        return pixels[relaxed_mask], True

    return pixels, True


def extract_uniform_feature_from_rgb(image: np.ndarray) -> UniformFeature:
    """RGB 배열에서 유니폼의 대표 RGB와 Lab 색상 특징을 계산합니다."""

    if image.ndim != 3 or image.shape[2] != 3 or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError("RGB 이미지 배열이 비어 있거나 형식이 올바르지 않습니다.")

    torso = crop_torso(image)
    selected, used_fallback = select_uniform_pixels(torso)

    # 중앙값은 흰 등번호나 작은 배경 조각처럼 튀는 색에 덜 흔들립니다.
    representative_rgb = np.median(selected, axis=0).round().astype(int)
    representative_lab = np.median(rgb_to_lab(selected), axis=0)

    return UniformFeature(
        rgb=tuple(int(value) for value in representative_rgb),
        lab=tuple(float(value) for value in representative_lab),
        selected_pixels=len(selected),
        torso_pixels=torso.shape[0] * torso.shape[1],
        used_fallback=used_fallback,
    )


def extract_uniform_feature(image_path: str) -> UniformFeature:
    """한 이미지 파일의 대표 RGB와 Lab 색상 특징을 계산합니다."""

    return extract_uniform_feature_from_rgb(load_rgb_image(image_path))
