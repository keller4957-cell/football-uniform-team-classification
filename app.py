"""Streamlit으로 실행하는 유니폼 색상 기반 팀 자동 분류기."""

from __future__ import annotations

from base64 import b64encode
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image

from src.classifier import AnalysisResult, TeamPalette, build_team_palettes, classify_images
from src.exporter import result_csv_bytes, save_result_csv
from src.loader import find_video_files
from src.overrides import apply_manual_overrides, load_manual_overrides, save_manual_overrides
from src.video_tracking import (
    GOALKEEPER_REFERENCE_TEAMS,
    VideoTrackingError,
    analyze_video,
    build_goalkeeper_references,
    build_tracking_area_preview,
    build_team_references,
    goalkeeper_reference_files,
    save_goalkeeper_reference_uploads,
    tracking_dependency_message,
    video_first_frame_rgb,
)


PROJECT_DIR = Path(__file__).resolve().parent
IMAGE_DIR = PROJECT_DIR / "data" / "player_images"
VIDEO_DIR = PROJECT_DIR / "data" / "player_videos"
GOALKEEPER_IMAGE_DIR = PROJECT_DIR / "data" / "goalkeeper_images"
RESULTS_DIR = PROJECT_DIR / "results"
OVERRIDES_PATH = RESULTS_DIR / "manual_team_overrides.csv"
DEFAULT_TRACKING_POLYGON = (
    (0.06, 0.07),
    (0.50, 0.07),
    (0.94, 0.07),
    (0.94, 0.46),
    (0.94, 0.85),
    (0.50, 0.85),
    (0.06, 0.85),
    (0.06, 0.46),
)

VERTEX_EDITOR_HTML = """
<div id="tracking-vertex-editor">
  <canvas aria-label="경기장 범위 꼭짓점 편집기"></canvas>
  <p>초록색 점을 마우스로 끌어 경기장 테두리에 맞추세요. 점을 놓으면 분석 설정에 저장됩니다.</p>
</div>
"""

VERTEX_EDITOR_CSS = """
#tracking-vertex-editor { width: 100%; user-select: none; }
#tracking-vertex-editor canvas {
  width: 100%; height: auto; display: block; border: 2px solid #46d96a;
  border-radius: 10px; cursor: grab; touch-action: none; box-sizing: border-box;
}
#tracking-vertex-editor canvas:active { cursor: grabbing; }
#tracking-vertex-editor p { margin: 0.45rem 0 0; color: #4b5563; font-size: 0.9rem; }
"""

VERTEX_EDITOR_JS = r"""
export default function(component) {
  const { parentElement, data, setStateValue } = component;
  const host = parentElement.querySelector("#tracking-vertex-editor");
  const canvas = host.querySelector("canvas");

  if (!host._editorState) {
    host._editorState = { imageUrl: null, image: null, points: [], dragging: null, initialized: false };
    const state = host._editorState;

    const limit = (value) => Math.max(0, Math.min(1, value));
    const canvasPoint = (event) => {
      const rectangle = canvas.getBoundingClientRect();
      return [
        limit((event.clientX - rectangle.left) / rectangle.width),
        limit((event.clientY - rectangle.top) / rectangle.height),
      ];
    };
    const redraw = () => {
      if (!state.image || !state.image.complete || !canvas.width || !canvas.height) return;
      const context = canvas.getContext("2d");
      context.clearRect(0, 0, canvas.width, canvas.height);
      context.drawImage(state.image, 0, 0, canvas.width, canvas.height);
      if (state.points.length < 3) return;

      const pixelPoints = state.points.map(([x, y]) => [x * canvas.width, y * canvas.height]);
      context.beginPath();
      pixelPoints.forEach(([x, y], index) => index ? context.lineTo(x, y) : context.moveTo(x, y));
      context.closePath();
      context.fillStyle = "rgba(50, 210, 90, 0.16)";
      context.fill();
      context.lineWidth = Math.max(2, canvas.width / 550);
      context.strokeStyle = "#45e06d";
      context.stroke();

      const rectangle = canvas.getBoundingClientRect();
      const radius = 9 * canvas.width / Math.max(rectangle.width, 1);
      context.font = `${Math.max(13, radius * 1.7)}px sans-serif`;
      context.textAlign = "center";
      context.textBaseline = "middle";
      pixelPoints.forEach(([x, y], index) => {
        context.beginPath();
        context.arc(x, y, radius, 0, Math.PI * 2);
        context.fillStyle = "#ecfff1";
        context.fill();
        context.lineWidth = Math.max(2, radius * 0.3);
        context.strokeStyle = "#0e8f34";
        context.stroke();
        context.fillStyle = "#12311c";
        context.fillText(String(index + 1), x, y + 1);
      });
    };
    state.redraw = redraw;

    canvas.addEventListener("pointerdown", (event) => {
      if (!state.image || state.points.length !== 8) return;
      const [pointX, pointY] = canvasPoint(event);
      const rectangle = canvas.getBoundingClientRect();
      const pickRadius = 24 / Math.max(rectangle.width, 1);
      let picked = -1;
      let nearestDistance = Number.POSITIVE_INFINITY;
      state.points.forEach(([x, y], index) => {
        const distance = Math.hypot(x - pointX, y - pointY);
        if (distance < pickRadius && distance < nearestDistance) {
          nearestDistance = distance;
          picked = index;
        }
      });
      if (picked >= 0) {
        state.dragging = picked;
        canvas.setPointerCapture(event.pointerId);
        event.preventDefault();
      }
    });
    canvas.addEventListener("pointermove", (event) => {
      if (state.dragging === null) return;
      state.points[state.dragging] = canvasPoint(event);
      redraw();
      event.preventDefault();
    });
    const finishDrag = (event) => {
      if (state.dragging === null) return;
      state.dragging = null;
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
      setStateValue("vertices", state.points.map(([x, y]) => [Number(x.toFixed(5)), Number(y.toFixed(5))]));
      redraw();
    };
    canvas.addEventListener("pointerup", finishDrag);
    canvas.addEventListener("pointercancel", finishDrag);
    new ResizeObserver(redraw).observe(canvas);
  }

  const state = host._editorState;
  const incoming = data || {};
  const imageChanged = Boolean(incoming.image_url && state.imageUrl !== incoming.image_url);
  if ((!state.initialized || imageChanged) && Array.isArray(incoming.vertices) && incoming.vertices.length === 8) {
    state.points = incoming.vertices.map(([x, y]) => [Number(x), Number(y)]);
  }
  if (imageChanged) {
    state.imageUrl = incoming.image_url;
    state.image = new Image();
    state.image.onload = () => {
      canvas.width = state.image.naturalWidth;
      canvas.height = state.image.naturalHeight;
      state.redraw();
    };
    state.image.src = incoming.image_url;
  }
  state.initialized = true;
  state.redraw();
}
"""

try:
    TRACKING_VERTEX_EDITOR = st.components.v2.component(
        "uniform_team_tracking_vertex_editor",
        html=VERTEX_EDITOR_HTML,
        css=VERTEX_EDITOR_CSS,
        js=VERTEX_EDITOR_JS,
    )
except AttributeError:
    TRACKING_VERTEX_EDITOR = None


def text_color_for(background_hex: str) -> str:
    red = int(background_hex[1:3], 16)
    green = int(background_hex[3:5], 16)
    blue = int(background_hex[5:7], 16)
    brightness = (red * 299 + green * 587 + blue * 114) / 1000
    return "#111827" if brightness > 160 else "#FFFFFF"


def show_palette(palette: TeamPalette) -> None:
    color = palette.hex_color
    text_color = text_color_for(color)
    st.markdown(
        f"""
        <div style="background:{color}; color:{text_color}; border-radius:12px;
                    padding:22px; min-height:130px; box-shadow:0 1px 3px #00000020;">
            <div style="font-size:1.15rem; font-weight:700;">{palette.team}</div>
            <div style="font-size:1.7rem; font-weight:800; margin-top:4px;">{color}</div>
            <div style="margin-top:13px;">선수 {palette.image_count}명 · 평균 밝기 {palette.average_lightness:.1f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_team_gallery(result: AnalysisResult, team: str) -> None:
    team_frame = result.frame.loc[result.frame["team"] == team]
    st.subheader(f"{team} · {len(team_frame)}명")
    columns = st.columns(4)
    for column, (_, player) in zip(columns * ((len(team_frame) + 3) // 4), team_frame.iterrows()):
        confidence = int(round(float(player["confidence"]) * 100))
        review_text = " · 직접 수정됨" if bool(player["manual_override"]) else " · 검토 필요" if bool(player["review_needed"]) else ""
        with column:
            st.image(
                player["image_path"],
                caption=f"{player['image_name']} · 신뢰도 {confidence}%{review_text}",
                width="stretch",
            )


def show_review_editor(result: AnalysisResult, overrides: dict[str, str]) -> None:
    """자동 분류가 애매한 선수의 최종 팀을 사람이 정하는 화면입니다."""

    unresolved = result.frame.loc[result.frame["review_needed"] & ~result.frame["manual_override"]]
    st.subheader("사람이 한 번 더 확인할 사진")
    st.caption("사진을 보고 최종 팀을 고른 뒤 ‘이 선택 저장’을 누르세요.")

    if unresolved.empty:
        st.success("현재 기준에서 아직 팀을 정해야 하는 사진이 없어요.")
    else:
        for _, player in unresolved.iterrows():
            image_column, selection_column = st.columns([1, 2])
            with image_column:
                st.image(player["image_path"], caption=player["image_name"], width="stretch")
            with selection_column:
                confidence = int(round(float(player["confidence"]) * 100))
                st.markdown(f"**자동 분류:** {player['auto_team']}  ")
                st.caption(f"자동 분류 신뢰도: {confidence}% · 대표 색: {player['representative_hex']}")
                selected_team = st.radio(
                    "최종 팀 선택",
                    options=("TEAM_A", "TEAM_B"),
                    index=0 if player["auto_team"] == "TEAM_A" else 1,
                    horizontal=True,
                    key=f"team_choice_{player['image_name']}",
                )
                if st.button("이 선택 저장", key=f"save_choice_{player['image_name']}", type="primary"):
                    overrides[player["image_name"]] = selected_team
                    save_manual_overrides(overrides, OVERRIDES_PATH)
                    st.rerun()
            st.divider()

    manually_set = result.frame.loc[result.frame["manual_override"]]
    if not manually_set.empty:
        with st.expander(f"직접 지정한 선수 {len(manually_set)}명 보기·되돌리기"):
            st.dataframe(
                manually_set[["image_name", "auto_team", "team", "confidence"]],
                column_config={"confidence": st.column_config.NumberColumn("자동 분류 신뢰도", format="%.0%%")},
                hide_index=True,
                width="stretch",
            )
            for _, player in manually_set.iterrows():
                if st.button(
                    f"{player['image_name']} 자동 분류로 되돌리기",
                    key=f"clear_choice_{player['image_name']}",
                ):
                    overrides.pop(player["image_name"], None)
                    save_manual_overrides(overrides, OVERRIDES_PATH)
                    st.rerun()


def show_goalkeeper_reference_editor() -> None:
    """팀별 골키퍼 유니폼 사진을 등록해 영상의 색상 기준으로 사용합니다."""

    st.subheader("각 팀별 골키퍼 색상")
    st.caption(
        "골키퍼의 상의가 잘 보이는 사진을 팀마다 1~5장 넣어 주세요. "
        "등록한 색상을 기준으로 영상에서는 짧게 `GK`라고 표시합니다."
    )

    uploaded_by_team = {}
    columns = st.columns(2)
    for column, team in zip(columns, GOALKEEPER_REFERENCE_TEAMS, strict=False):
        reference_paths = goalkeeper_reference_files(GOALKEEPER_IMAGE_DIR, team)
        with column:
            st.markdown(f"**{team} 골키퍼**")
            st.caption(f"현재 등록된 사진: {len(reference_paths)}장")
            uploaded_by_team[team] = st.file_uploader(
                f"{team} 골키퍼 사진 선택",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key=f"goalkeeper_upload_{team}",
            )
            if reference_paths:
                st.image(
                    [str(path) for path in reference_paths[:4]],
                    caption=[path.name for path in reference_paths[:4]],
                    width="stretch",
                )

    if st.button("골키퍼 사진 저장", key="save_goalkeeper_references", type="primary"):
        saved_count = 0
        for team, uploads in uploaded_by_team.items():
            upload_data = [(upload.name, upload.getvalue()) for upload in uploads]
            saved_count += len(save_goalkeeper_reference_uploads(team, upload_data, GOALKEEPER_IMAGE_DIR))
        if saved_count:
            st.success(f"골키퍼 사진 {saved_count}장을 저장했습니다. 다음 영상 분석부터 바로 사용됩니다.")
            st.rerun()
        else:
            st.info("먼저 TEAM_A 또는 TEAM_B 골키퍼 사진을 한 장 이상 선택해 주세요.")

    references = build_goalkeeper_references(GOALKEEPER_IMAGE_DIR)
    missing_teams = [team for team in GOALKEEPER_REFERENCE_TEAMS if f"{team}_GK" not in references]
    if missing_teams:
        st.info(f"아직 {', '.join(missing_teams)} 골키퍼 사진이 없습니다. 등록 전에는 초록색 골키퍼만 임시로 GK 처리합니다.")
    else:
        st.success("두 팀 골키퍼 색상 기준이 준비되었습니다. 영상 분석 시 팀별 GK를 구분합니다.")


def _to_image_data_url(rgb_image) -> str:
    """첫 장면을 브라우저의 꼭짓점 편집기에 전달할 작은 JPEG 주소로 바꿉니다."""

    image_bytes = BytesIO()
    Image.fromarray(rgb_image).save(image_bytes, format="JPEG", quality=85)
    encoded_image = b64encode(image_bytes.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded_image}"


def show_interactive_tracking_polygon_editor(video_path: Path) -> tuple[tuple[float, float], ...]:
    """첫 장면 위에서 여덟 꼭짓점을 직접 끌어 움직이는 편집기를 보여 줍니다."""

    saved_polygon = st.session_state.get("tracking_polygon_vertices", DEFAULT_TRACKING_POLYGON)
    try:
        polygon = tuple((float(x), float(y)) for x, y in saved_polygon)
    except (TypeError, ValueError):
        polygon = DEFAULT_TRACKING_POLYGON
    if len(polygon) != 8 or not all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in polygon):
        polygon = DEFAULT_TRACKING_POLYGON

    if TRACKING_VERTEX_EDITOR is None:
        st.warning("현재 Streamlit 버전에서는 꼭짓점을 직접 끌 수 없어 기본 범위를 사용합니다.")
        return polygon

    try:
        first_frame = video_first_frame_rgb(video_path)
    except VideoTrackingError as error:
        st.warning(str(error))
        return polygon

    component_result = TRACKING_VERTEX_EDITOR(
        key="tracking_polygon_editor",
        data={"image_url": _to_image_data_url(first_frame), "vertices": [list(point) for point in polygon]},
        default={"vertices": [list(point) for point in polygon]},
        height="content",
        on_vertices_change=lambda: None,
    )
    returned_vertices = component_result.get("vertices", polygon)
    try:
        returned_polygon = tuple((float(x), float(y)) for x, y in returned_vertices)
    except (TypeError, ValueError):
        returned_polygon = polygon
    if len(returned_polygon) == 8 and all(0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 for x, y in returned_polygon):
        st.session_state["tracking_polygon_vertices"] = returned_polygon
        return returned_polygon
    return polygon


def show_video_tracking_section(classification_frame) -> None:
    """원본 경기 영상에 선수 추적 번호와 팀 라벨을 붙이는 화면입니다."""

    st.divider()
    st.header("영상 속 선수 팀 추적")
    st.caption("선수를 찾고 같은 선수에게 번호를 붙인 뒤, 유니폼 색으로 TEAM_A/B를 표시합니다.")

    video_paths = find_video_files(VIDEO_DIR)
    if not video_paths:
        st.info("`data/player_videos` 폴더에 MP4 영상을 넣으면 여기에서 선택할 수 있어요.")
        return

    selected_video = st.selectbox("분석할 원본 영상", options=video_paths, format_func=lambda path: path.name)
    st.video(str(selected_video))
    dependency_status = tracking_dependency_message()
    if dependency_status:
        dependency_message, dependency_command = dependency_status
        st.warning(dependency_message)
        st.code(dependency_command, language="powershell")
        st.caption("설치가 끝난 뒤 PowerShell에서 앱을 한 번 껐다가 다시 실행해 주세요.")
        return

    st.subheader("영상 추적 설정")
    label_size_percent = st.slider(
        "팀 표시 글자 크기",
        min_value=25,
        max_value=50,
        value=40,
        step=5,
        help="박스 크기는 그대로 두고, 박스 위 팀 표시 글자만 현재 크기의 25~50%로 줄입니다.",
    )
    st.caption("등록한 골키퍼 유니폼 색상은 팀별로 구분하되, 영상의 글자는 짧게 `GK`로 표시됩니다.")

    occlusion_column, display_column = st.columns(2)
    with occlusion_column:
        occlusion_hold_seconds = st.slider(
            "가려짐 유지 시간",
            min_value=0.3,
            max_value=2.0,
            value=1.0,
            step=0.1,
            help="다른 선수 뒤에 가려져 탐지되지 않아도, 마지막 위치와 팀 정보를 이 시간만큼 기억합니다.",
        )
    with display_column:
        draw_occluded_boxes = st.checkbox(
            "가려진 선수의 옅은 박스 보이기",
            value=True,
            help="끄면 추적 번호와 팀은 기억하지만, 가려진 동안의 마지막 위치 박스는 보이지 않습니다.",
        )
    st.caption("옅은 박스는 시간이 지날수록 더 투명해지고, 선수가 다시 보이면 원래 박스로 이어집니다.")

    only_track_court = st.checkbox(
        "경기장 안쪽 선수만 추적하기",
        value=True,
        help="관중석, 벤치, 심판처럼 경기장 밖에 있는 사람에게는 박스를 만들지 않습니다.",
    )
    tracking_polygon = None
    if only_track_court:
        st.caption(
            "아래 초록색 점을 직접 잡아 끌면 팔각형이 움직입니다. 마우스를 놓기 전에도 "
            "변하는 모양이 바로 보이며, 놓는 순간 분석 설정에 저장됩니다."
        )
        tracking_polygon = show_interactive_tracking_polygon_editor(selected_video)

    detector_confidence = st.slider(
        "선수 찾기 기준",
        min_value=0.10,
        max_value=0.70,
        value=0.25,
        step=0.05,
        help="값을 낮추면 선수를 더 많이 찾지만, 잘못 찾는 박스도 늘어날 수 있어요.",
    )
    st.info("처음 분석할 때는 선수 탐지 모델 파일이 한 번 내려받아집니다. 영상 길이에 따라 몇 분 걸릴 수 있어요.")

    goalkeeper_references = build_goalkeeper_references(GOALKEEPER_IMAGE_DIR)
    goalkeeper_reference_key = ":".join(
        f"{path.name}-{path.stat().st_mtime_ns}"
        for team in GOALKEEPER_REFERENCE_TEAMS
        for path in goalkeeper_reference_files(GOALKEEPER_IMAGE_DIR, team)
    )
    region_key = (
        "all"
        if tracking_polygon is None
        else ":".join(f"{coordinate:.2f}" for point in tracking_polygon for coordinate in point)
    )
    result_key = (
        f"video_tracking::{selected_video.resolve()}::{detector_confidence:.2f}::"
        f"{label_size_percent}::{occlusion_hold_seconds:.1f}::{draw_occluded_boxes}::"
        f"{region_key}::{goalkeeper_reference_key}"
    )
    if st.button("영상 분석 시작", type="primary", key="start_video_tracking"):
        progress_bar = st.progress(0, text="영상 준비 중...")
        status = st.empty()

        def update_progress(current_frame: int, total_frames: int) -> None:
            if total_frames > 0:
                percent = min(int(current_frame / total_frames * 100), 100)
                progress_bar.progress(percent, text=f"영상 분석 중... {current_frame:,} / {total_frames:,} 프레임")
            else:
                status.info(f"영상 분석 중... {current_frame:,} 프레임")

        try:
            references = build_team_references(classification_frame)
            with st.spinner("선수 위치와 팀을 추적하고 있어요. 창을 닫지 말고 기다려 주세요..."):
                tracking_result = analyze_video(
                    selected_video,
                    references,
                    RESULTS_DIR,
                    detector_confidence=detector_confidence,
                    label_size_percent=label_size_percent,
                    tracking_polygon=tracking_polygon,
                    goalkeeper_references=goalkeeper_references,
                    occlusion_hold_seconds=occlusion_hold_seconds,
                    draw_occluded_boxes=draw_occluded_boxes,
                    progress_callback=update_progress,
                )
            st.session_state[result_key] = tracking_result
            progress_bar.progress(100, text="완료했어요.")
        except VideoTrackingError as error:
            progress_bar.empty()
            st.error(str(error))

    tracking_result = st.session_state.get(result_key)
    if tracking_result:
        st.success(
            f"완료: {tracking_result.processed_frames:,}프레임에서 선수 위치 {tracking_result.track_observations:,}건을 기록했어요."
        )
        st.video(str(tracking_result.output_video))
        video_bytes = tracking_result.output_video.read_bytes()
        csv_bytes = tracking_result.output_csv.read_bytes()
        first, second = st.columns(2)
        with first:
            st.download_button(
                "팀 라벨 영상 MP4 내려받기",
                data=video_bytes,
                file_name=tracking_result.output_video.name,
                mime="video/mp4",
            )
        with second:
            st.download_button(
                "선수 추적 CSV 내려받기",
                data=csv_bytes,
                file_name=tracking_result.output_csv.name,
                mime="text/csv",
            )


def main() -> None:
    st.set_page_config(page_title="유니폼 팀 분류기", page_icon="🏀", layout="wide")
    st.title("유니폼 색상 기반 팀 자동 분류기")
    st.caption("선수 사진 76장에서 유니폼의 대표 색을 찾아 두 팀으로 묶습니다.")

    with st.sidebar:
        st.header("분석 설정")
        review_margin = st.slider(
            "검토 필요 기준",
            min_value=0.05,
            max_value=0.45,
            value=0.18,
            step=0.01,
            help="값을 크게 하면 두 팀 사이에서 망설이는 사진을 더 많이 표시합니다.",
        )
        st.info("첫 버전은 폴더에 들어 있는 선수 사진을 자동으로 분석합니다.")
        st.caption("TEAM_A는 평균적으로 더 어두운 유니폼 묶음입니다.")

    try:
        with st.spinner("선수 사진에서 유니폼 색을 찾고 있어요..."):
            result = classify_images(IMAGE_DIR, review_margin)
            manual_overrides = load_manual_overrides(OVERRIDES_PATH)
            result.frame = apply_manual_overrides(result.frame, manual_overrides)
            result.palettes = build_team_palettes(result.frame)
            saved_csv = save_result_csv(result.frame, RESULTS_DIR)
    except (FileNotFoundError, ValueError) as error:
        st.error(f"분석을 시작할 수 없어요: {error}")
        return

    review_count = int((result.frame["review_needed"] & ~result.frame["manual_override"]).sum())
    manual_count = int(result.frame["manual_override"].sum())
    photo_tab, video_tab = st.tabs(["사진으로 팀 나누기", "영상 속 선수 팀 추적"])

    with photo_tab:
        if result.image_errors:
            st.warning(f"{len(result.image_errors)}장의 사진을 읽지 못했어요.")
            with st.expander("읽지 못한 파일 보기"):
                st.code("\n".join(result.image_errors))

        first, second, third, fourth = st.columns(4)
        first.metric("읽은 선수 사진", f"{len(result.frame)}장", f"입력 {result.input_count}장")
        second.metric("검토 필요", f"{review_count}장")
        third.metric("직접 지정", f"{manual_count}장")
        fourth.metric("팀 수", "2팀")

        st.subheader("팀 대표 색상")
        palette_columns = st.columns(2)
        for column, palette in zip(palette_columns, result.palettes):
            with column:
                show_palette(palette)

        with st.expander(f"TEAM_A 선수 사진 {int((result.frame['team'] == 'TEAM_A').sum())}장 보기"):
            show_team_gallery(result, "TEAM_A")
        with st.expander(f"TEAM_B 선수 사진 {int((result.frame['team'] == 'TEAM_B').sum())}장 보기"):
            show_team_gallery(result, "TEAM_B")
        with st.expander(f"사람이 조정해야 하는 사진 {review_count}장", expanded=review_count > 0):
            show_review_editor(result, manual_overrides)
        with st.expander("각 팀별 골키퍼 색상 등록"):
            show_goalkeeper_reference_editor()

        st.download_button(
            "분류 결과 CSV 내려받기",
            data=result_csv_bytes(result.frame),
            file_name="team_classification.csv",
            mime="text/csv",
        )
        st.caption(f"가장 최근 결과도 `{saved_csv.relative_to(PROJECT_DIR)}`에 저장했습니다.")

    with video_tab:
        show_video_tracking_section(result.frame)


if __name__ == "__main__":
    main()
