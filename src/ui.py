"""Professional Workspace styling and small HTML pieces for the page.

The layout is a working tool, not a landing page: a white sidebar
with navigation and model status, a small top bar, and white panels
on a light grey background. Ink navy text, orange only for the
primary Predict/Detect action. The drawing page is white with a
visible dot grid (visual overlay only, never in the model input).
System fonts only; the logo is self-hosted, no CDN anything.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path

import numpy as np
from PIL import Image

from src.preprocessing import extract_ink

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"

PAGE_CSS = """
<style>
  .stApp {
      background: #f4f6f8; color: #182238;
      font-family: 'Segoe UI', system-ui, -apple-system, Roboto, sans-serif;
  }
  /* Hide Streamlit chrome, keep the sidebar collapse control usable. */
  header[data-testid="stHeader"] { background: transparent; }
  div[data-testid="stToolbar"] { display: none; }
  div[data-testid="stDecoration"] { display: none; }
  #MainMenu { visibility: hidden; }
  footer { display: none; }
  .block-container {
      max-width: 1280px;
      padding-top: 1.6rem;
      padding-bottom: 2rem;
      padding-left: 2rem;
      padding-right: 2rem;
  }
  h1, h2, h3, p, li, label, .stMarkdown {
      font-family: 'Segoe UI', system-ui, -apple-system, Roboto, sans-serif;
      color: #182238;
  }

  /* ---------- Sidebar ---------- */
  section[data-testid="stSidebar"] {
      background: #ffffff !important;
      border-right: 1px solid #e2e7ee;
      min-width: 264px !important;
      max-width: 264px !important;
  }
  section[data-testid="stSidebar"] > div { background: #ffffff !important; }
  section[data-testid="stSidebar"] .block-container {
      padding-top: 1.3rem; padding-left: 1.1rem; padding-right: 1.1rem;
  }
  .ws-brand { display: flex; align-items: center; gap: 11px; margin-bottom: 4px; }
  .ws-brand svg { width: 42px; height: 42px; display: block; flex: 0 0 auto; }
  .ws-brand .name { font-size: 19px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; }
  .ws-brand .name .accent { color: #e86a2c; }
  .ws-brand .sub {
      font-size: 11.5px; color: #667085; margin-top: 2px;
      line-height: 1.3; white-space: nowrap;
  }
  .ws-nav-title {
      font-size: 11px; font-weight: 700; letter-spacing: 0.1em;
      text-transform: uppercase; color: #98a2b3;
      margin: 22px 0 8px 10px;
  }
  /* Sidebar radio styled as a navigation menu. */
  section[data-testid="stSidebar"] div[data-testid="stRadio"] div[role="radiogroup"] {
      display: flex; flex-direction: column; gap: 2px;
  }
  section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"] {
      display: flex; align-items: center; width: 100%;
      padding: 9px 12px; margin: 0; border-radius: 8px; cursor: pointer;
  }
  section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:hover {
      background: #f1f4f8;
  }
  section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
      display: none;
  }
  section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"] p {
      font-size: 14.5px; font-weight: 600; color: #344054; margin: 0;
  }
  section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
      background: #eef2f7;
      box-shadow: inset 3px 0 0 #e86a2c;
  }
  section[data-testid="stSidebar"] div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
      color: #182238; font-weight: 750;
  }
  .ws-side-status {
      border-top: 1px solid #e2e7ee; margin-top: 26px; padding: 16px 10px 0 10px;
      font-size: 13px; color: #475467; line-height: 1.55;
  }
  .ws-side-status .title {
      font-size: 11px; font-weight: 700; letter-spacing: 0.1em;
      text-transform: uppercase; color: #98a2b3; margin-bottom: 7px;
  }
  .ws-dot {
      display: inline-block; width: 8px; height: 8px; border-radius: 50%;
      background: #1a9e54; margin-right: 7px; vertical-align: 1px;
  }
  .ws-side-status b { color: #182238; }

  /* ---------- Top bar ---------- */
  .ws-topbar {
      display: flex; justify-content: space-between; align-items: flex-start;
      gap: 16px; flex-wrap: wrap; margin-bottom: 18px;
  }
  .ws-topbar h1 { font-size: 21px; font-weight: 750; margin: 0; letter-spacing: -0.01em; }
  .ws-topbar .sub { font-size: 13.5px; color: #667085; margin-top: 3px; }
  .ws-pill {
      font-size: 12.5px; font-weight: 650; color: #175c33;
      border: 1px solid #cdeeda; border-radius: 999px; padding: 6px 13px;
      background: #ecfdf3; white-space: nowrap; margin-top: 2px;
  }
  .ws-pill.warn { color: #8a5a00; border-color: #f0dfae; background: #fff8e1; }

  /* ---------- Panels ---------- */
  /* Only bordered containers (st.container(border=True)) get the
     panel look. Streamlit wraps every block in this element; the
     plain wrappers carry the empty emotion class, bordered ones do
     not, so exclude the plain class. */
  div[data-testid="stVerticalBlockBorderWrapper"]:not(.st-emotion-cache-0) {
      background: #ffffff;
      border: 1px solid #e2e7ee !important;
      border-radius: 10px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04);
      padding: 18px 20px;
  }
  .ws-panel-title { font-size: 15px; font-weight: 750; margin: 0 0 2px 0; }
  .ws-panel-sub { font-size: 13px; color: #667085; margin: 0 0 14px 0; line-height: 1.5; }
  .ws-steps { font-size: 13.5px; color: #344054; line-height: 1.65; margin: 0 0 14px 0; padding-left: 19px; }
  .ws-steps li { margin-bottom: 3px; }
  .ws-note { font-size: 12.5px; color: #667085; line-height: 1.55; margin-top: 12px; }

  /* Toolbar labels */
  .block-container div[data-testid="stRadio"] > label,
  .block-container div[data-testid="stSlider"] > label {
      font-size: 13px; font-weight: 650; color: #475467;
  }
  /* Pen / Eraser as a segmented control. */
  .block-container div[data-testid="stRadio"] div[role="radiogroup"] {
      display: inline-flex; gap: 0;
  }
  .block-container div[data-testid="stRadio"] label[data-baseweb="radio"] {
      display: flex; align-items: center; margin: 0; cursor: pointer;
      padding: 7px 11px; background: #ffffff;
      border: 1px solid #d0d7e2;
  }
  .block-container div[data-testid="stRadio"] label[data-baseweb="radio"]:first-child {
      border-radius: 8px 0 0 8px;
  }
  .block-container div[data-testid="stRadio"] label[data-baseweb="radio"]:last-child {
      border-radius: 0 8px 8px 0; border-left: none;
  }
  .block-container div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
      display: none;
  }
  .block-container div[data-testid="stRadio"] label[data-baseweb="radio"] p {
      font-size: 14px; font-weight: 650; color: #344054; margin: 0;
  }
  .block-container div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) {
      background: #182238;
  }
  .block-container div[data-testid="stRadio"] label[data-baseweb="radio"]:has(input:checked) p {
      color: #ffffff;
  }

  /* Canvas frame: white writing page with a clearly visible dot
     grid, like a notebook page. The dots are a visual overlay only
     (pointer-events: none) - they are never part of the canvas
     image, so the model input and empty-canvas detection stay clean. */
  iframe[title="streamlit_drawable_canvas.st_canvas"] {
      border: 1px solid #d9dee6 !important;
      border-radius: 8px;
      background-color: #ffffff;
  }
  div[data-testid="stElementContainer"]:has(
      > iframe[title="streamlit_drawable_canvas.st_canvas"]
  ) {
      position: relative;
  }
  div[data-testid="stElementContainer"]:has(
      > iframe[title="streamlit_drawable_canvas.st_canvas"]
  )::after {
      content: "";
      position: absolute;
      inset: 0;
      border-radius: 8px;
      background-image: radial-gradient(
          circle, rgba(24, 34, 56, 0.30) 1.6px, transparent 1.7px
      );
      background-size: 24px 24px;
      background-position: 12px 12px;
      pointer-events: none;
      z-index: 2;
  }

  /* Camera preview: neat contained size, not full column width.
     Display only - the captured photo data stays full resolution. */
  div[data-testid="stCameraInput"] { max-width: 520px; width: 100%; }
  div[data-testid="stCameraInput"] video,
  div[data-testid="stCameraInput"] img {
      max-width: 100%; height: auto;
      border-radius: 8px; border: 1px solid #d9dee6;
  }
  div[data-testid="stCameraInput"] label {
      font-size: 13px; font-weight: 650; color: #475467;
  }
  section[data-testid="stFileUploaderDropzone"] {
      background: #fbfcfd; border: 1.5px dashed #c4cdd9; border-radius: 10px;
  }
  div[data-testid="stFileUploader"] > label {
      font-size: 13px; font-weight: 650; color: #475467;
  }

  /* Buttons */
  .stButton > button {
      border-radius: 8px; font-weight: 650; font-size: 14.5px;
      padding: 0.55rem 1rem; border: 1px solid #d0d7e2;
      background: #ffffff; color: #182238;
  }
  .stButton > button:hover { background: #f6f8fa; border-color: #98a2b3; color: #182238; }
  .stButton > button[kind="primary"] {
      background: #e86a2c; border-color: #e86a2c; color: #ffffff;
  }
  .stButton > button[kind="primary"]:hover {
      background: #d95d20; border-color: #d95d20; color: #ffffff;
  }
  .stButton > button:disabled { opacity: 0.5; }

  /* Alerts and expander */
  div[data-testid="stAlert"] { border-radius: 8px; font-size: 13.5px; }
  div[data-testid="stExpander"] details {
      border: 1px solid #e2e7ee; border-radius: 8px; background: #fbfcfd;
  }
  div[data-testid="stExpander"] summary { font-size: 13.5px; font-weight: 650; color: #344054; }

  /* ---------- Result panel (light) ---------- */
  .ws-result .label {
      font-size: 11px; letter-spacing: 0.1em; text-transform: uppercase;
      color: #98a2b3; font-weight: 700;
  }
  .ws-result .you-wrote { font-size: 16px; font-weight: 750; margin-top: 5px; }
  .ws-result .bigrow { display: flex; align-items: flex-end; gap: 18px; margin: 6px 0 4px 0; }
  .ws-result .big {
      font-size: 92px; font-weight: 800; line-height: 0.95; color: #182238;
      letter-spacing: -0.03em;
  }
  .ws-result .big.empty { color: #c4cdd9; }
  .ws-result .conf { padding-bottom: 10px; }
  .ws-result .conf b { font-size: 25px; display: block; line-height: 1.1; }
  .ws-result .conf span { font-size: 12.5px; color: #667085; }
  .ws-bar { margin-top: 11px; }
  .ws-bar .row {
      display: flex; justify-content: space-between;
      font-size: 12.5px; color: #475467; margin-bottom: 5px;
  }
  .ws-track { height: 7px; background: #edf0f4; border-radius: 99px; overflow: hidden; }
  .ws-fill { height: 100%; background: #e86a2c; border-radius: 99px; }
  .ws-compare {
      display: flex; align-items: center; gap: 12px; margin-top: 16px;
      border-top: 1px solid #eef1f5; padding-top: 14px;
  }
  .ws-compare figure { margin: 0; text-align: center; }
  .ws-compare img {
      width: 80px; height: 80px; object-fit: contain;
      background: #ffffff; border: 1px solid #e2e7ee; border-radius: 8px;
      padding: 5px; display: block;
  }
  .ws-compare img.cleaned { background: #101828; image-rendering: pixelated; }
  .ws-compare figcaption { font-size: 10.5px; color: #667085; margin-top: 6px; line-height: 1.35; }
  .ws-compare .arrow { font-size: 18px; color: #e86a2c; font-weight: 700; }
  .ws-result .message {
      font-size: 13px; line-height: 1.55; color: #475467;
      border-top: 1px solid #eef1f5; padding-top: 12px; margin-top: 14px;
  }
  .ws-result .message.warn {
      background: #fffaeb; border: 1px solid #f5e3ac; border-radius: 8px;
      padding: 10px 12px; color: #7a5200;
  }
  .ws-empty-note { font-size: 13.5px; color: #667085; line-height: 1.6; margin-top: 10px; }

  /* ---------- History table ---------- */
  .ws-table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  .ws-table th {
      text-align: left; font-size: 11px; letter-spacing: 0.08em;
      text-transform: uppercase; color: #98a2b3; font-weight: 700;
      padding: 8px 10px; border-bottom: 1px solid #e2e7ee;
  }
  .ws-table td {
      padding: 9px 10px; border-bottom: 1px solid #eef1f5;
      color: #344054; vertical-align: middle;
  }
  .ws-table tr:last-child td { border-bottom: none; }
  .ws-table .thumb {
      width: 44px; height: 44px; object-fit: contain; background: #ffffff;
      border: 1px solid #e2e7ee; border-radius: 7px; padding: 3px; display: block;
  }
  .ws-table .digit { font-size: 22px; font-weight: 800; color: #182238; }
  .ws-source {
      font-size: 12px; font-weight: 650; color: #344054;
      background: #f1f4f8; border-radius: 999px; padding: 3px 10px;
  }

  /* ---------- Model information ---------- */
  .ws-metric {
      background: #ffffff; border: 1px solid #e2e7ee; border-radius: 10px;
      box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04); padding: 16px 18px;
  }
  .ws-metric .label {
      font-size: 11px; letter-spacing: 0.08em; text-transform: uppercase;
      color: #98a2b3; font-weight: 700;
  }
  .ws-metric .value { font-size: 27px; font-weight: 800; margin-top: 4px; letter-spacing: -0.02em; }
  .ws-metric .sub { font-size: 12.5px; color: #667085; margin-top: 2px; }
  .ws-kv { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  .ws-kv td { padding: 9px 10px; border-bottom: 1px solid #eef1f5; vertical-align: top; }
  .ws-kv tr:last-child td { border-bottom: none; }
  .ws-kv td:first-child { color: #667085; font-weight: 650; width: 190px; }
  .ws-kv td:last-child { color: #182238; }

  /* ---------- Hybrid modes ---------- */
  .ws-result .big-text {
      font-size: 44px; font-weight: 800; line-height: 1.12;
      color: #182238; letter-spacing: 0.01em; margin: 8px 0 2px 0;
      overflow-wrap: anywhere;
  }
  .ws-result .big-text.words { font-size: 30px; line-height: 1.25; }
  .ws-result .sub-answer { font-size: 14px; color: #475467; margin-top: 6px; line-height: 1.55; }
  .ws-result .sub-answer b { color: #182238; }
  .ws-chips { display: flex; flex-wrap: wrap; gap: 7px; margin-top: 14px; }
  .ws-chip {
      border: 1px solid #e2e7ee; background: #fbfcfd; border-radius: 8px;
      padding: 7px 10px; text-align: center; min-width: 52px;
  }
  .ws-chip .ch { font-size: 20px; font-weight: 800; color: #182238; line-height: 1.1; }
  .ws-chip .cf { font-size: 11px; color: #667085; margin-top: 2px; }
  .ws-chip.weak { border-color: #f5e3ac; background: #fffaeb; }
  .ws-match {
      border-radius: 8px; padding: 12px 14px; font-size: 14px;
      line-height: 1.55; margin-top: 14px;
  }
  .ws-match.yes { background: #ecfdf3; border: 1px solid #b7e6c8; color: #175c33; }
  .ws-match.no { background: #fffaeb; border: 1px solid #f5e3ac; color: #7a5200; }
  .ws-samples { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .ws-samples img {
      height: 44px; max-width: 150px; object-fit: contain;
      background: #ffffff; border: 1px solid #e2e7ee; border-radius: 7px;
      padding: 3px;
  }

  .ws-footer {
      border-top: 1px solid #e2e7ee; margin-top: 26px; padding-top: 13px;
      font-size: 12.5px; color: #98a2b3;
      display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
</style>
"""


def logo_svg() -> str:
    """Inline the self-hosted logo so the page never depends on a CDN."""
    return (ASSETS_DIR / "logo.svg").read_text(encoding="utf-8")


def sidebar_brand_html() -> str:
    return f"""
    <div class="ws-brand">
      {logo_svg()}
      <div>
        <div class="name">Ink<span class="accent">Sight</span> AI</div>
        <div class="sub">Handwritten Digit Recognition</div>
      </div>
    </div>
    <div class="ws-nav-title">Workspace</div>
    """


def sidebar_status_html(accuracy_text: str | None) -> str:
    accuracy_line = (
        f"Test accuracy <b>{accuracy_text}</b><br>" if accuracy_text else ""
    )
    return f"""
    <div class="ws-side-status">
      <div class="title">Model status</div>
      <span class="ws-dot"></span><b>Model ready</b><br>
      CNN · MNIST dataset<br>
      {accuracy_line}
    </div>
    """


def topbar_html(title: str, subtitle: str, accuracy_text: str | None) -> str:
    if accuracy_text:
        pill = (
            f'<div class="ws-pill"><span class="ws-dot"></span>'
            f"Model ready · {accuracy_text} test accuracy</div>"
        )
    else:
        pill = '<div class="ws-pill warn">Model metrics not found</div>'
    return f"""
    <div class="ws-topbar">
      <div>
        <h1>{title}</h1>
        <div class="sub">{subtitle}</div>
      </div>
      {pill}
    </div>
    """


def footer_html() -> str:
    return """
    <div class="ws-footer">
      <span>InkSight AI · Handwritten Digit Recognition System ·
      CNN models trained on MNIST and EMNIST</span>
      <span>Python · TensorFlow/Keras · Streamlit</span>
    </div>
    """


def format_percent(score: float) -> str:
    """Confidence for display; never a flat 100% claim."""
    percent = score * 100
    if percent >= 99.95:
        return ">99.9%"
    return f"{percent:.1f}%"


def _bar(digit: int, score: float) -> str:
    percent = score * 100
    width = max(1.5, percent)
    return f"""
    <div class="ws-bar">
      <div class="row"><span>Digit {digit}</span><span>{format_percent(score)}</span></div>
      <div class="ws-track"><div class="ws-fill" style="width:{width:.1f}%"></div></div>
    </div>
    """


def _png_data_uri(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def drawing_thumbnail_uri(canvas_image, max_size: int = 180) -> str | None:
    """Small picture of the user's own drawing, cropped to the ink.

    Shown in the result panel and history so the user can compare the
    handwriting they drew with the digit the model read.
    """
    try:
        ink = extract_ink(canvas_image)
        mask = ink > 0
        if not mask.any():
            return None
        rows = np.where(np.any(mask, axis=1))[0]
        cols = np.where(np.any(mask, axis=0))[0]
        pad = 14
        top = max(0, rows[0] - pad)
        bottom = min(ink.shape[0], rows[-1] + pad + 1)
        left = max(0, cols[0] - pad)
        right = min(ink.shape[1], cols[-1] + pad + 1)
        crop = (255.0 - ink[top:bottom, left:right]).astype(np.uint8)
        image = Image.fromarray(crop).convert("RGB")
        image.thumbnail((max_size, max_size), Image.LANCZOS)
        return _png_data_uri(image)
    except Exception:
        return None


def photo_thumbnail_uri(photo, max_size: int = 240) -> str | None:
    """Small copy of the user's camera/uploaded photo for the result panel."""
    try:
        if isinstance(photo, Image.Image):
            image = photo.convert("RGB")
        else:
            image = Image.fromarray(np.asarray(photo)[:, :, :3].astype(np.uint8))
        image.thumbnail((max_size, max_size), Image.LANCZOS)
        return _png_data_uri(image)
    except Exception:
        return None


def cleaned_image_uri(processed: np.ndarray) -> str:
    """The exact 28x28 image the model saw, enlarged so pixels are visible."""
    pixels = (np.asarray(processed, dtype=np.float32) * 255).astype(np.uint8)
    image = Image.fromarray(pixels).convert("RGB")
    image = image.resize((140, 140), Image.NEAREST)
    return _png_data_uri(image)


def empty_result_html() -> str:
    return """
    <div class="ws-result">
      <div class="label">Result</div>
      <div class="bigrow">
        <div class="big empty">–</div>
        <div class="conf"><b>No prediction yet</b>
        <span>waiting for a digit</span></div>
      </div>
      <p class="ws-empty-note">Draw a digit, show one to the camera, or
      upload a photo. The result will show here which digit you wrote,
      with your own drawing or photo next to the answer.</p>
    </div>
    """


def result_html(
    prediction,
    low_confidence: bool,
    drawing_uri: str | None = None,
    cleaned_uri: str | None = None,
    verb: str = "You wrote",
    source: str = "Drawn",
) -> str:
    if low_confidence:
        if source == "Drawn":
            advice = "Draw the digit bigger and clearer, in the middle of the page, then predict again."
        else:
            advice = (
                "Retake the photo closer, in brighter light, with a "
                "thicker dark pen on plain white paper."
            )
        message = (
            f'<p class="message warn">The model is not very sure about '
            f"this one. {advice}</p>"
        )
    else:
        message = (
            '<p class="message">Prediction complete. Show another digit '
            "whenever you are ready.</p>"
        )
    bars = "".join(_bar(digit, score) for digit, score in prediction.top_scores)

    compare = ""
    if drawing_uri or cleaned_uri:
        drawing_caption = "Your drawing" if source == "Drawn" else "Your photo"
        drawing_figure = (
            f'<figure><img src="{drawing_uri}" alt="{drawing_caption}">'
            f"<figcaption>{drawing_caption}</figcaption></figure>"
            if drawing_uri
            else ""
        )
        cleaned_figure = (
            f'<figure><img class="cleaned" src="{cleaned_uri}" '
            'alt="Cleaned 28 by 28 image the model saw">'
            "<figcaption>What the model saw<br>(28 × 28 cleaned)</figcaption></figure>"
            if cleaned_uri
            else ""
        )
        arrow = '<div class="arrow">→</div>' if drawing_uri and cleaned_uri else ""
        compare = (
            f'<div class="ws-compare">{drawing_figure}{arrow}'
            f"{cleaned_figure}</div>"
        )

    return f"""
    <div class="ws-result">
      <div class="label">Prediction result</div>
      <div class="you-wrote">{verb}: {prediction.digit}</div>
      <div class="bigrow">
        <div class="big">{prediction.digit}</div>
        <div class="conf">
          <b>{format_percent(prediction.confidence)}</b>
          <span>model confidence</span>
        </div>
      </div>
      {bars}
      {compare}
      {message}
    </div>
    """


def history_table_html(history: list[dict]) -> str:
    rows = []
    for entry in history:
        thumbnail = (
            f'<img class="thumb" src="{entry["drawing_uri"]}" alt="Your writing">'
            if entry.get("drawing_uri")
            else ""
        )
        label = entry.get("label", entry.get("digit", ""))
        rows.append(
            f"""
            <tr>
              <td>{thumbnail}</td>
              <td class="digit">{label}</td>
              <td>{format_percent(entry['confidence'])}</td>
              <td><span class="ws-source">{entry.get('source', 'Drawn')}</span></td>
              <td>{entry['time']}</td>
            </tr>
            """
        )
    return f"""
    <table class="ws-table">
      <thead>
        <tr><th>Your writing</th><th>Recognised</th><th>Confidence</th>
        <th>Source</th><th>Time</th></tr>
      </thead>
      <tbody>{''.join(rows)}</tbody>
    </table>
    """


def metric_card_html(label: str, value: str, sub: str) -> str:
    return f"""
    <div class="ws-metric">
      <div class="label">{label}</div>
      <div class="value">{value}</div>
      <div class="sub">{sub}</div>
    </div>
    """


# ---------------------------------------------------------------------------
# Hybrid mode result panels (number / English words / signs / signature)
# ---------------------------------------------------------------------------

import html as _html


def _chips_html(items: list[tuple[str, float]]) -> str:
    """Per-character confidence chips; weak readings are highlighted."""
    chips = []
    for character, confidence in items:
        weak = " weak" if confidence < 0.60 else ""
        chips.append(
            f'<div class="ws-chip{weak}"><div class="ch">'
            f"{_html.escape(str(character))}</div>"
            f'<div class="cf">{format_percent(confidence)}</div></div>'
        )
    return f'<div class="ws-chips">{"".join(chips)}</div>'


def _warnings_html(warnings: list[str]) -> str:
    return "".join(
        f'<p class="message warn">{_html.escape(warning)}</p>'
        for warning in warnings
    )


def _writing_figure_html(writing_uri: str | None, caption: str) -> str:
    if not writing_uri:
        return ""
    return (
        '<div class="ws-compare"><figure>'
        f'<img src="{writing_uri}" alt="{caption}" '
        'style="width:auto;height:80px;max-width:260px">'
        f"<figcaption>{caption}</figcaption></figure></div>"
    )


def hybrid_empty_result_html(mode_label: str, guidance: str) -> str:
    return f"""
    <div class="ws-result">
      <div class="label">{_html.escape(mode_label)} result</div>
      <div class="bigrow">
        <div class="big empty">–</div>
        <div class="conf"><b>No reading yet</b>
        <span>waiting for writing</span></div>
      </div>
      <p class="ws-empty-note">{_html.escape(guidance)}</p>
    </div>
    """


def number_result_html(result, verb: str, writing_uri: str | None = None) -> str:
    chips = _chips_html(
        [(str(reading.digit), reading.confidence) for reading in result.readings]
    )
    words_line = (
        f'<p class="sub-answer">In English words: '
        f"<b>{_html.escape(result.words)}</b></p>"
        if result.words
        else ""
    )
    return f"""
    <div class="ws-result">
      <div class="label">Number result</div>
      <div class="you-wrote">{verb} the number:</div>
      <div class="big-text">{_html.escape(result.digits)}</div>
      {words_line}
      <p class="sub-answer">Average digit confidence
      <b>{format_percent(result.mean_confidence)}</b> ·
      weakest digit <b>{format_percent(result.weakest_confidence)}</b></p>
      {chips}
      {_writing_figure_html(writing_uri, "Your writing")}
      {_warnings_html(result.warnings)}
      <p class="message">Digits are read one by one and joined.
      Separated digits give the correct full number; touching digits
      can be misread.</p>
    </div>
    """


def text_result_html(result, verb: str, writing_uri: str | None = None) -> str:
    chips = _chips_html(
        [(reading.letter, reading.confidence) for reading in result.readings]
    )
    value_line = (
        f'<p class="sub-answer">This is a number in words. '
        f"Numeric value: <b>{_html.escape(str(result.numeric_value))}</b></p>"
        if result.numeric_value is not None
        else ""
    )
    return f"""
    <div class="ws-result">
      <div class="label">English words result</div>
      <div class="you-wrote">{verb}:</div>
      <div class="big-text words">{_html.escape(result.text)}</div>
      {value_line}
      <p class="sub-answer">Average letter confidence
      <b>{format_percent(result.mean_confidence)}</b></p>
      {chips}
      {_writing_figure_html(writing_uri, "Your writing")}
      {_warnings_html(result.warnings)}
      <p class="message">Letters are read one by one in capital
      letters. Separated capital letters work best; joined or
      cursive writing is not supported.</p>
    </div>
    """


def sign_result_html(result, verb: str, writing_uri: str | None = None) -> str:
    alternatives = "".join(
        f"""
        <div class="ws-bar">
          <div class="row"><span>{_html.escape(sign)} · {_html.escape(name)}</span>
          <span>{format_percent(score)}</span></div>
          <div class="ws-track"><div class="ws-fill" style="width:{max(1.5, score * 100):.1f}%"></div></div>
        </div>
        """
        for sign, name, score in result.alternatives
    )
    return f"""
    <div class="ws-result">
      <div class="label">Sign result</div>
      <div class="you-wrote">{verb} the sign:</div>
      <div class="bigrow">
        <div class="big">{_html.escape(result.sign)}</div>
        <div class="conf">
          <b>{format_percent(result.confidence)}</b>
          <span>{_html.escape(result.name)}</span>
        </div>
      </div>
      {alternatives}
      {_writing_figure_html(writing_uri, "Your writing")}
      {_warnings_html(result.warnings)}
      <p class="message">One sign at a time, drawn big. Supported
      signs: + - = % @ # $ ? ! * / . , : ; ( )</p>
    </div>
    """


def signature_result_html(result, writing_uri: str | None = None) -> str:
    if result.matched:
        match_line = (
            f'<div class="ws-match yes"><b>Signature matched: '
            f"{_html.escape(result.name)}</b><br>Similarity "
            f"{result.similarity:.1f}% (match level "
            f"{result.threshold:.0f}%). Average over enrolled "
            f"samples: {result.mean_similarity:.1f}%.</div>"
        )
    else:
        match_line = (
            f'<div class="ws-match no"><b>Signature not matched.</b><br>'
            f"Similarity {result.similarity:.1f}% is below the match "
            f"level of {result.threshold:.0f}%. Write the pattern "
            "again in your normal style, same size and speed as when "
            "you enrolled it.</div>"
        )
    return f"""
    <div class="ws-result">
      <div class="label">Signature pattern result</div>
      {match_line}
      {_writing_figure_html(writing_uri, "Writing just checked")}
      <p class="message">This is shape pattern matching for this
      project only. It is not identity proof and not legal or
      security verification.</p>
    </div>
    """


def ink_thumbnail_uri(ink, max_width: int = 420, max_height: int = 160) -> str | None:
    """Picture of hybrid writing ink (dark on white) for panels/history."""
    try:
        array = np.asarray(ink, dtype=np.float32)
        mask = array > 0
        if not mask.any():
            return None
        rows = np.where(np.any(mask, axis=1))[0]
        cols = np.where(np.any(mask, axis=0))[0]
        pad = 12
        top = max(0, rows[0] - pad)
        bottom = min(array.shape[0], rows[-1] + pad + 1)
        left = max(0, cols[0] - pad)
        right = min(array.shape[1], cols[-1] + pad + 1)
        crop = (255.0 - array[top:bottom, left:right]).astype(np.uint8)
        image = Image.fromarray(crop).convert("RGB")
        image.thumbnail((max_width, max_height), Image.LANCZOS)
        return _png_data_uri(image)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Auto-detect result panel (one page, detected type shown first)
# ---------------------------------------------------------------------------


def auto_empty_result_html() -> str:
    return """
    <div class="ws-result">
      <div class="label">Result</div>
      <div class="bigrow">
        <div class="big empty">–</div>
        <div class="conf"><b>No reading yet</b>
        <span>waiting for writing</span></div>
      </div>
      <p class="ws-empty-note">Write anything on the one page - a
      digit, a full number, English words or your name, one sign, or
      your signature pattern - then press Recognise. The detected
      type and the answer will show here.</p>
    </div>
    """


def auto_result_html(result, verb: str, writing_uri: str | None = None) -> str:
    chips = _chips_html(result.chips) if result.chips else ""
    also = (
        f'<p class="sub-answer">Also possible: '
        f"<b>{_html.escape(result.also_possible)}</b>. If that is "
        "what you wrote, write it bigger and clearer and try "
        "again.</p>"
        if result.also_possible
        else ""
    )
    big_class = "big-text words" if len(result.value) > 6 else "big-text"
    return f"""
    <div class="ws-result">
      <div class="label">Detected type: {_html.escape(result.detected_type)}</div>
      <div class="you-wrote">{verb}:</div>
      <div class="{big_class}">{_html.escape(result.value)}</div>
      <p class="sub-answer">{_html.escape(result.detail)}</p>
      <p class="sub-answer">Confidence
      <b>{format_percent(result.confidence)}</b></p>
      {chips}
      {also}
      {_writing_figure_html(writing_uri, "Your writing")}
      {_warnings_html(result.warnings)}
      <p class="message">Auto-detected on one page - no mode was
      selected. Separated characters work best for numbers and
      words; joined or cursive writing is not reliably read.</p>
    </div>
    """
