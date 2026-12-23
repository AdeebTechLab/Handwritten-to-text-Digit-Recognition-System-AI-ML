"""InkSight AI - Handwritten Digit Recognition System.

One writing page. The user writes anything - a single digit, a full
number, English words or a name, one sign, or their signature
pattern - by drawing, camera, or upload, and presses one Recognise
button. The system auto-detects what kind of writing it is and
shows the result with its detected type. No mode selection.

Sidebar: Auto detect (the one page), History, Model information.
Signature enrollment lives in a small expander on the Auto page;
samples stay only on this computer.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import io
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from src import ui
from src.auto_detect import recognise_auto
from src.hybrid_common import HybridInputError, ink_from_input
from src.hybrid_signature import (
    SAMPLES_NEEDED,
    delete_enrollment,
    ink_from_signature_input,
    load_enrollment,
    save_enrollment,
    verify_signature,
)
from src.hybrid_signs import load_signs_model
from src.hybrid_words import (
    HybridModelError,
    load_hybrid_metrics,
    load_letters_model,
)
from src.model_service import ModelNotFoundError, load_metrics, load_model

BASE_DIR = Path(__file__).resolve().parent
FAVICON = BASE_DIR / "assets" / "favicon.png"
REPORTS_DIR = BASE_DIR / "reports"

PAGES = ["Auto detect", "History", "Model information"]
SOURCES = ["Draw", "Camera", "Upload"]
SOURCE_LABELS = {"Draw": "Drawn", "Camera": "Camera", "Upload": "Upload"}


@st.cache_resource(show_spinner="Loading the trained model...")
def get_model():
    return load_model()


# Letters/signs models load lazily on first Recognise, so the page
# itself never depends on them.
@st.cache_resource(show_spinner="Loading the English letters model...")
def get_letters_model():
    return load_letters_model()


@st.cache_resource(show_spinner="Loading the signs model...")
def get_signs_model():
    return load_signs_model()


def html(markup: str, sidebar: bool = False) -> None:
    """Render an HTML block.

    Leading whitespace is stripped line by line, because Markdown
    would otherwise treat indented HTML as a code block.
    """
    cleaned = "\n".join(line.strip() for line in markup.splitlines())
    target = st.sidebar if sidebar else st
    target.markdown(cleaned, unsafe_allow_html=True)



def init_state() -> None:
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("page", PAGES[0])
    st.session_state.setdefault("auto_result", None)
    st.session_state.setdefault("auto_notice", None)
    st.session_state.setdefault("auto_canvas_version", 0)
    st.session_state.setdefault("sig_samples", [])
    st.session_state.setdefault("sig_notice", None)


def photo_to_array(uploaded_file) -> np.ndarray:
    """Turn a camera capture or uploaded file into an RGB array."""
    image = Image.open(io.BytesIO(uploaded_file.getvalue())).convert("RGB")
    return np.asarray(image)



def _hybrid_input(mode: str, source: str, key_prefix: str):
    """Render the Draw/Camera/Upload input; return (image, clear_pressed).

    The returned image is a canvas array for Draw, an RGB array for
    Camera/Upload, or None when nothing has been captured yet.
    """
    if source == "Draw":
        tool_column, brush_column = st.columns([1.25, 1])
        with tool_column:
            tool = st.radio(
                "Tool",
                ["Pen", "Eraser"],
                horizontal=True,
                key=f"{key_prefix}_tool",
                help="Eraser paints over mistakes with the page colour.",
            )
        with brush_column:
            brush_size = st.slider(
                "Brush size",
                min_value=6,
                max_value=30,
                value=14,
                key=f"{key_prefix}_brush",
            )
        height, width = 380, 680
        canvas_result = st_canvas(
            fill_color="rgba(24, 34, 56, 0)",
            stroke_width=brush_size,
            stroke_color="#182238" if tool == "Pen" else "#ffffff",
            background_color="#ffffff",
            display_toolbar=False,
            update_streamlit=True,
            height=height,
            width=width,
            drawing_mode="freedraw",
            key=f"{key_prefix}_canvas_{st.session_state[key_prefix + '_canvas_version']}",
        )
        image = None if canvas_result is None else canvas_result.image_data
        return image
    if source == "Camera":
        camera_column, _ = st.columns([17, 3])
        with camera_column:
            photo = st.camera_input(
                "Take a photo of the writing", key=f"{key_prefix}_camera"
            )
        if photo is None:
            html(
                '<p class="ws-note">Dark pen on plain white paper, '
                "good light, writing filling most of the photo. Your "
                "browser will ask for camera permission - press "
                "<b>Allow</b>.</p>"
            )
            return None
        st.image(photo, caption="Your photo", width=520)
        return photo_to_array(photo)
    uploaded = st.file_uploader(
        "Choose a photo",
        type=["jpg", "jpeg", "png"],
        key=f"{key_prefix}_upload",
    )
    if uploaded is None:
        return None
    st.image(uploaded, caption="Your photo", width=520)
    return photo_to_array(uploaded)



def _show_notice_from(state_key: str) -> None:
    notice = st.session_state[state_key]
    if notice:
        kind, text = notice
        getattr(st, kind)(text)


def _signature_action(action: str, image, source: str, name: str) -> None:
    source_label = SOURCE_LABELS[source]
    try:
        if image is None:
            raise HybridInputError(
                "Nothing to use yet. Write your signature pattern "
                "on the page, take a photo, or upload a photo first."
            )
        cropped = ink_from_signature_input(image, source_label)
        if action == "add":
            if len(st.session_state.sig_samples) >= SAMPLES_NEEDED:
                st.session_state.sig_notice = (
                    "warning",
                    f"{SAMPLES_NEEDED} samples are already collected. "
                    "Save the pattern, or clear the samples to start "
                    "again.",
                )
                return
            st.session_state.sig_samples.append(cropped)
            count = len(st.session_state.sig_samples)
            st.session_state.sig_notice = (
                "success",
                f"Sample {count} of {SAMPLES_NEEDED} collected. "
                + (
                    "Now save the pattern."
                    if count >= SAMPLES_NEEDED
                    else "Write the pattern again in your normal style."
                ),
            )
        else:  # check
            result = verify_signature(cropped)
            st.session_state.sig_result = (
                result,
                ui.ink_thumbnail_uri(cropped, max_width=300, max_height=110),
            )
            st.session_state.sig_notice = (
                "success" if result.matched else "warning",
                (
                    f"Signature matched: {result.name} "
                    f"({result.similarity:.1f}% similarity)."
                    if result.matched
                    else "Signature not matched "
                    f"({result.similarity:.1f}% similarity)."
                ),
            )
    except HybridInputError as error:
        st.session_state.sig_notice = ("warning", str(error))
    except Exception as error:  # never crash the whole app
        st.session_state.sig_notice = (
            "error",
            f"Signature pattern step failed ({type(error).__name__}). "
            "Auto detect still works for digits, numbers, words, and signs.",
        )




# ---------------------------------------------------------------------------
# Auto detect page: one writing page for every type of writing
# ---------------------------------------------------------------------------


def _optional_model(loader):
    """Load a hybrid model, or None - auto-detect degrades, never crashes."""
    try:
        return loader()
    except Exception:
        return None


def run_auto(image, source: str) -> None:
    """Auto-detect the writing type, recognise it, record history."""
    source_label = SOURCE_LABELS[source]
    verb = "You wrote" if source == "Draw" else "You showed"
    try:
        if image is None:
            raise HybridInputError(
                "Nothing to read yet. Write on the page, take a "
                "photo, or upload a photo first."
            )
        ink = ink_from_input(image, source_label)
        writing_uri = ui.ink_thumbnail_uri(ink, max_width=300, max_height=110)
        result = recognise_auto(
            image,
            source_label,
            get_model(),
            letters_model=_optional_model(get_letters_model),
            signs_model=_optional_model(get_signs_model),
        )
    except (HybridInputError, HybridModelError, ModelNotFoundError) as error:
        st.session_state.auto_notice = ("warning", str(error))
        return
    except Exception as error:  # never crash the whole app
        st.session_state.auto_notice = (
            "error",
            "Recognition failed on that input "
            f"({type(error).__name__}). Try clearer, separated writing.",
        )
        return

    st.session_state.auto_result = (result, verb, writing_uri)
    st.session_state.history.insert(
        0,
        {
            "label": result.value,
            "confidence": result.confidence,
            "time": datetime.now().strftime("%H:%M:%S"),
            "source": f"{result.detected_type} · {source_label}",
            "drawing_uri": writing_uri,
        },
    )
    st.session_state.auto_notice = (
        "success",
        f"Detected type: {result.detected_type}. {result.detail} "
        f"Confidence: {ui.format_percent(result.confidence)}.",
    )


def auto_result_panel() -> None:
    with st.container(border=True):
        stored = st.session_state.auto_result
        if stored is None:
            html(ui.auto_empty_result_html())
            return
        result, verb, writing_uri = stored
        html(ui.auto_result_html(result, verb, writing_uri))
        if result.digit_scores:
            with st.expander("Confidence scores for all 10 digits"):
                for digit, score in enumerate(result.digit_scores):
                    label_column, bar_column, value_column = st.columns([1, 4, 1])
                    label_column.write(f"Digit {digit}")
                    bar_column.progress(min(1.0, max(0.0, score)))
                    value_column.write(ui.format_percent(score))


def public_hosting() -> bool:
    """True when INKSIGHT_PUBLIC_HOSTING is set (env var or secret).

    Signature samples are stored in one shared folder on the server
    disk. On a public cloud host that folder would be shared by
    every visitor and wiped on restart, so enrollment is disabled
    there. Local runs never set this flag and are unchanged.
    """
    value = os.environ.get("INKSIGHT_PUBLIC_HOSTING", "")
    if not value:
        try:
            value = str(st.secrets.get("INKSIGHT_PUBLIC_HOSTING", ""))
        except Exception:
            value = ""
    enabled = value.strip().lower() in {"1", "true", "yes"}
    if enabled:
        # Let src.auto_detect use the same flag for its message.
        os.environ["INKSIGHT_PUBLIC_HOSTING"] = "1"
    return enabled


def enroll_expander(image, source: str) -> None:
    """Compact signature enrollment, on the same one page."""
    if public_hosting():
        with st.expander("Enroll signature pattern · local only"):
            html(
                '<p class="ws-panel-sub">Signature enrollment is '
                "turned off on this public website. Samples would "
                "be stored in one shared folder on the server, "
                "where other visitors could replace or delete "
                "them, and the folder is wiped when the server "
                "restarts. Run InkSight AI on your own computer "
                "to enroll and check your signature pattern; "
                "samples then stay only on that computer.</p>"
            )
        return
    enrollment = load_enrollment()
    samples = st.session_state.sig_samples
    status = (
        f"Enrolled: {enrollment.name} ({len(enrollment.sample_files)} samples)"
        if enrollment
        else "No signature pattern enrolled yet"
    )
    with st.expander(f"Enroll signature pattern · {status}"):
        html(
            '<p class="ws-panel-sub">Write your name in your own '
            f"specific signature pattern {SAMPLES_NEEDED} times on "
            "the page above, pressing Add sample each time, then "
            "Save pattern. After that, Auto detect recognises your "
            "pattern and shows your name. Samples stay only on this "
            "computer.</p>"
        )
        name = st.text_input(
            "Display name for this pattern",
            value=enrollment.name if enrollment else "Muhammad Akhtar",
            key="sig_name",
        )
        html(
            f'<p class="ws-panel-sub">Samples collected now: '
            f"<b>{len(samples)} of {SAMPLES_NEEDED}</b></p>"
        )
        if samples:
            thumbnails = "".join(
                f'<img src="{ui.ink_thumbnail_uri(sample, max_width=220, max_height=70)}" '
                'alt="Signature sample">'
                for sample in samples
            )
            html(f'<div class="ws-samples">{thumbnails}</div>')
        add_column, save_column, clear_column = st.columns(3)
        with add_column:
            if st.button(
                "Add sample", use_container_width=True, key="sig_add"
            ):
                _signature_action("add", image, source, name)
                st.rerun()
        with save_column:
            if st.button(
                "Save pattern",
                type="primary",
                use_container_width=True,
                key="sig_save",
                disabled=len(samples) < SAMPLES_NEEDED,
            ):
                try:
                    saved = save_enrollment(name, samples)
                    st.session_state.sig_samples = []
                    st.session_state.sig_notice = (
                        "success",
                        f"Signature pattern saved for {saved.name} "
                        "on this computer only. Now write it again "
                        "and press Recognise.",
                    )
                except HybridInputError as error:
                    st.session_state.sig_notice = ("warning", str(error))
                st.rerun()
        with clear_column:
            if st.button(
                "Clear samples",
                use_container_width=True,
                key="sig_clear_samples",
                disabled=not samples,
            ):
                st.session_state.sig_samples = []
                st.rerun()
        if enrollment and st.button(
            "Delete enrolled pattern", key="sig_delete"
        ):
            delete_enrollment()
            st.session_state.sig_notice = (
                "success",
                "Enrolled signature pattern deleted from this computer.",
            )
            st.rerun()
        _show_notice_from("sig_notice")


def auto_page() -> None:
    source = st.radio(
        "Input",
        SOURCES,
        horizontal=True,
        key="auto_source",
    )
    st.write("")
    input_column, result_column = st.columns([1.35, 0.85], gap="large")

    with input_column:
        with st.container(border=True):
            html(
                '<p class="ws-panel-title">Write anything</p>'
                '<p class="ws-panel-sub">One page for everything: a '
                "digit, a full number, English words or your name, "
                "one sign, or your signature pattern. No mode to "
                "select - press <b>Recognise</b> and the system "
                "auto-detects the type. Write clearly, with "
                "separated characters for numbers and words.</p>"
            )
            image = _hybrid_input("Auto", source, "auto")
            clear_column, read_column = st.columns([1, 1.6])
            with clear_column:
                if st.button(
                    "Clear writing",
                    use_container_width=True,
                    key="auto_clear",
                    disabled=source != "Draw",
                ):
                    st.session_state.auto_canvas_version += 1
                    st.session_state.auto_notice = None
                    st.rerun()
            with read_column:
                if st.button(
                    "Recognise",
                    type="primary",
                    use_container_width=True,
                    key="auto_read",
                ):
                    run_auto(image, source)
                    st.rerun()
        _show_notice_from("auto_notice")
        enroll_expander(image, source)

    with result_column:
        auto_result_panel()


def history_page() -> None:
    history = st.session_state.history
    with st.container(border=True):
        total_column, clear_column = st.columns([3, 1])
        with total_column:
            html(
                '<p class="ws-panel-title">Recognition history</p>'
                f'<p class="ws-panel-sub">Total recognised: '
                f"<b>{len(history)}</b> · newest first</p>"
            )
        with clear_column:
            if st.button(
                "Clear history", use_container_width=True, disabled=not history
            ):
                st.session_state.history = []
                st.session_state.auto_result = None
                st.session_state.auto_notice = None
                st.rerun()

        if not history:
            html(
                '<p class="ws-empty-note">Nothing recognised yet. '
                "Write anything on the Auto detect page - a digit, "
                "a number, words, a sign, or your signature pattern "
                "- and it will be listed here with its detected "
                "type, picture, confidence, source, and time.</p>"
            )
        else:
            html(ui.history_table_html(history))

    html(
        '<p class="ws-note">History is kept for this browser session '
        "only. Refreshing the page starts a fresh history.</p>"
    )




def model_page(metrics: dict | None) -> None:
    if not metrics:
        with st.container(border=True):
            html(
                '<p class="ws-panel-title">Model information</p>'
                '<p class="ws-empty-note">Training metrics were not '
                "found next to the model, so no accuracy is shown. Run "
                "<code>python train_model.py</code> to train the model "
                "and generate its report.</p>"
            )
        return

    accuracy = metrics.get("test_accuracy")
    loss = metrics.get("test_loss")
    cards = [
        (
            "Test accuracy",
            f"{accuracy * 100:.2f}%" if accuracy is not None else "-",
            f"on {metrics.get('test_samples', 0):,} unseen test images",
        ),
        (
            "Test loss",
            f"{loss:.4f}" if loss is not None else "-",
            "lower is better",
        ),
        (
            "Training images",
            f"{metrics.get('train_samples', 0):,}",
            "MNIST training set",
        ),
        (
            "Epochs trained",
            str(metrics.get("epochs_trained", "-")),
            "best weights restored",
        ),
    ]
    for column, (label, value, sub) in zip(st.columns(4), cards):
        with column:
            html(ui.metric_card_html(label, value, sub))

    st.write("")
    detail_column, steps_column = st.columns(2, gap="large")
    with detail_column:
        with st.container(border=True):
            html('<p class="ws-panel-title">Training details</p>')
            rows = [
                ("Dataset", metrics.get("dataset", "MNIST")),
                ("Architecture", metrics.get("architecture", "-")),
                ("Augmentation", metrics.get("augmentation", "-")),
                ("Trained at", metrics.get("trained_at", "-")),
                ("Model file", "model/inksight_cnn.keras"),
            ]
            table = "".join(
                f"<tr><td>{name}</td><td>{value}</td></tr>"
                for name, value in rows
            )
            html(f'<table class="ws-kv">{table}</table>')
            html(
                '<p class="ws-note">There is <b>one writing page</b>: '
                "you write anything and press Recognise. The system "
                "auto-detects the type - digit, full number, English "
                "words, sign, or signature pattern - and routes it "
                "to the right model. Measured results for every type "
                "are below.</p>"
            )

    with steps_column:
        with st.container(border=True):
            html(
                '<p class="ws-panel-title">How a digit is read</p>'
                '<ol class="ws-steps">'
                "<li><b>You write</b> one digit - on the drawing page, "
                "or on paper for the camera.</li>"
                "<li><b>The image is cleaned:</b> ink is found, cropped, "
                "scaled into a 20x20 box, centred in a 28x28 frame by "
                "centre of mass, and normalised - the same format MNIST "
                "training images use.</li>"
                "<li><b>The CNN answers</b> with a probability for every "
                "digit from 0 to 9. The highest one is shown with its "
                "confidence.</li>"
                "</ol>"
                '<p class="ws-note">Camera and uploaded photos get one '
                "extra step first: the photo is compared with a blurred "
                "copy of itself to find ink even under uneven light, "
                "small specks are removed, and the largest ink region "
                "is kept as the digit.</p>"
            )


    hybrid_metrics = load_hybrid_metrics()
    st.write("")
    with st.container(border=True):
        html('<p class="ws-panel-title">Hybrid recognition models</p>')
        if not hybrid_metrics:
            html(
                '<p class="ws-empty-note">Hybrid model metrics were '
                "not found. Run <code>python train_hybrid_models.py"
                "</code> to train the letters and signs models.</p>"
            )
        else:
            rows = []
            letters = hybrid_metrics.get("letters")
            if letters:
                rows.append((
                    "English letters",
                    f"{letters['test_accuracy'] * 100:.2f}% on "
                    f"{letters['test_samples']:,} EMNIST test letters. "
                    + letters.get("limit", ""),
                ))
            signs = hybrid_metrics.get("signs")
            if signs:
                rows.append((
                    "Signs",
                    f"{signs['test_accuracy'] * 100:.2f}% on "
                    f"{signs['test_samples']:,} test signs ("
                    + signs.get("test_description", "synthetic")
                    + "). " + signs.get("limit", ""),
                ))
            number = hybrid_metrics.get("number")
            if number:
                rows.append((
                    "Full numbers",
                    f"Per-digit {number['per_digit_accuracy'] * 100:.2f}%, "
                    f"full-number exact match "
                    f"{number['exact_match_rate'] * 100:.2f}% on "
                    f"{number['samples']:,} composed test numbers "
                    f"({number.get('lengths', '')}). Exact match falls "
                    "as numbers get longer, because every digit must "
                    "be read correctly.",
                ))
            signature = hybrid_metrics.get("signature")
            if signature:
                rows.append((
                    "Signature pattern",
                    "Shape similarity against locally enrolled "
                    f"samples; match level {signature['threshold']:.0f}%. "
                    "Pattern matching only, not identity proof.",
                ))
            table = "".join(
                f"<tr><td>{name}</td><td>{value}</td></tr>"
                for name, value in rows
            )
            html(f'<table class="ws-kv">{table}</table>')
            html(
                '<p class="ws-note">99% is the target for every mode. '
                "The numbers above are the measured results on held-"
                "out test data, shown exactly as measured - a mode "
                "below 99% is shown below 99%, with the writing "
                "guidance on the Auto detect page giving the best results.</p>"
            )

    report_images = [
        ("training_history.png", "Training history"),
        ("sample_predictions.png", "Sample predictions"),
        ("confusion_matrix.png", "Confusion matrix"),
    ]
    available = [
        (REPORTS_DIR / name, caption)
        for name, caption in report_images
        if (REPORTS_DIR / name).exists()
    ]
    if available:
        st.write("")
        html('<p class="ws-panel-title">Training reports</p>')
        for column, (path, caption) in zip(st.columns(len(available)), available):
            with column:
                with st.container(border=True):
                    st.image(str(path), caption=caption, use_container_width=True)



PAGE_HEADINGS = {
    "Auto detect": (
        "Auto detect",
        "Write anything on one page - digit, number, English words, "
        "sign, or signature pattern. The system detects the type.",
    ),
    "History": (
        "Prediction history",
        "Everything recognised in this session, with its detected "
        "type, source, and time.",
    ),
    "Model information": (
        "Model information",
        "Training results and how auto-detect reads your writing.",
    ),
}


def main() -> None:
    st.set_page_config(
        page_title="InkSight AI - Handwritten Digit Recognition",
        page_icon=str(FAVICON) if FAVICON.exists() else None,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state()
    html(ui.PAGE_CSS)

    metrics = load_metrics()
    accuracy_text = None
    if metrics and metrics.get("test_accuracy") is not None:
        accuracy_text = f"{metrics['test_accuracy'] * 100:.2f}%"

    # Sidebar: brand, navigation menu, model status.
    html(ui.sidebar_brand_html(), sidebar=True)
    page = st.sidebar.radio(
        "Workspace",
        PAGES,
        key="page",
        label_visibility="collapsed",
    )
    html(ui.sidebar_status_html(accuracy_text), sidebar=True)

    title, subtitle = PAGE_HEADINGS[page]
    html(ui.topbar_html(title, subtitle, accuracy_text))

    if page == "Auto detect":
        auto_page()
    elif page == "History":
        history_page()
    else:
        model_page(metrics)

    html(ui.footer_html())


if __name__ == "__main__":
    main()
