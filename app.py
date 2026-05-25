from __future__ import annotations

import json
import sys
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_ROOT.parent.parent
SRC = PROJECT_ROOT / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from common.html_ui import (  # noqa: E402
    article_card,
    asset_url,
    bar_summary,
    hero,
    image_data_uri,
    key_value_list,
    media_cards,
    message,
    metric_grid,
    panel,
    preview_table,
    raw_html,
    section,
    serve_app,
    submit_button,
    tab_links,
)
from image_classification import config  # noqa: E402
from image_classification.ingest import extract_image_features_from_pil  # noqa: E402


def load_project_model():
    if config.MODEL_ARTIFACT_PATH.exists():
        return joblib.load(config.MODEL_ARTIFACT_PATH)
    return None


def load_imagenet_mobilenet():
    try:
        from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, decode_predictions, preprocess_input
        from tensorflow.keras.preprocessing import image as keras_image
    except ImportError:
        return None
    model = MobileNetV2(weights="imagenet")
    return model, preprocess_input, decode_predictions, keras_image


def classify_with_project_model(image: Image.Image) -> pd.DataFrame:
    model = load_project_model()
    if model is None:
        return pd.DataFrame()
    features = extract_image_features_from_pil(image)
    features["image_area"] = features["width"] * features["height"]
    rgb = [features["mean_red"], features["mean_green"], features["mean_blue"]]
    features["color_variance"] = float(np.var(rgb))
    features["green_blue_ratio"] = features["mean_green"] / max(features["mean_blue"], 0.01)
    frame = pd.DataFrame([features])
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(frame)[0]
        labels = getattr(model, "classes_", None)
        if labels is None and hasattr(model, "named_steps"):
            labels = model.named_steps["model"].classes_
        return pd.DataFrame({"label": labels, "confidence": probabilities}).sort_values("confidence", ascending=False)
    return pd.DataFrame({"label": model.predict(frame), "confidence": [1.0]})


def classify_with_imagenet(image: Image.Image):
    loaded = load_imagenet_mobilenet()
    if loaded is None:
        return None
    model, preprocess_input, decode_predictions, keras_image = loaded
    resized = image.convert("RGB").resize((224, 224))
    array = keras_image.img_to_array(resized)
    batch = np.expand_dims(array, axis=0)
    predictions = model.predict(preprocess_input(batch), verbose=0)
    return decode_predictions(predictions, top=5)[0]


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def render_request(context) -> str:
    upload = context.file("image")
    image = Image.open(BytesIO(upload.data)).convert("RGB") if upload else None
    project_predictions = classify_with_project_model(image) if image is not None else pd.DataFrame()
    fallback_predictions = classify_with_imagenet(image) if image is not None and project_predictions.empty else None
    report = json.loads(config.EVALUATION_REPORT_PATH.read_text(encoding="utf-8")) if config.EVALUATION_REPORT_PATH.exists() else {}
    metrics = report.get("metrics", {})
    current_view = context.value("view", "overview")

    upload_body = raw_html(
        f"""
        <form method="post" enctype="multipart/form-data">
          <label for="image">Upload waste image</label>
          <input id="image" name="image" type="file" accept=".png,.jpg,.jpeg,.webp">
          <div class="button-row">{submit_button("Classify image")}</div>
        </form>
        """
    )
    if image is not None:
        upload_body += f'<div class="media-card"><img src="{image_data_uri(image)}" alt="uploaded image"><div class="caption">Uploaded preview</div></div>'
    if not project_predictions.empty:
        upload_body += preview_table(project_predictions.assign(confidence=project_predictions["confidence"].astype(float).round(4)), 6)
    elif fallback_predictions:
        rows = [{"label": label.replace("_", " "), "confidence": round(float(confidence), 4)} for _, label, confidence in fallback_predictions]
        upload_body += message("warning", "Project model is unavailable, so the optional ImageNet fallback is being used for this upload.")
        upload_body += preview_table(pd.DataFrame(rows), 6)
    else:
        upload_body += message("info", "Upload an image to classify. If the local waste classifier is missing, the app falls back to the optional ImageNet path when TensorFlow is available.")

    diagnostics = _read_csv(config.MISCLASSIFIED_EXAMPLES_PATH)
    diag_cards = []
    for row in diagnostics.head(6).itertuples():
        if isinstance(row.image_path, str) and row.image_path and Path(row.image_path).exists():
            caption = f"Observed {row.class_name} · predicted {row.prediction} · conf {float(row.confidence):.3f}"
            diag_cards.append((Path(row.image_path).name, asset_url(Path(row.image_path)), caption))
        if isinstance(row.nearest_exemplar_path, str) and row.nearest_exemplar_path and Path(row.nearest_exemplar_path).exists():
            caption = f"Nearest exemplar {row.nearest_exemplar_label} · dist {float(row.nearest_exemplar_distance):.3f}"
            diag_cards.append((Path(row.nearest_exemplar_path).name, asset_url(Path(row.nearest_exemplar_path)), caption))

    advanced_body = preview_table(_read_csv(config.GRAD_CAM_OUTPUTS_PATH), 10)
    tf_report = json.loads(config.TENSORFLOW_MODEL_REPORT_PATH.read_text(encoding="utf-8")) if config.TENSORFLOW_MODEL_REPORT_PATH.exists() else {}
    if tf_report:
        advanced_body += key_value_list(
            [
                ("Transfer accuracy", f"{float(tf_report.get('metrics', {}).get('accuracy', 0)):.3f}"),
                ("Transfer f1 macro", f"{float(tf_report.get('metrics', {}).get('f1_macro', 0)):.3f}"),
                ("Promotable", "Yes" if tf_report.get("promotable") else "No"),
                ("Backend", str(tf_report.get("backend", "tensorflow")).replace("_", " ")),
            ]
        )
        advanced_body += preview_table(_read_csv(config.TENSORFLOW_PREDICTIONS_PATH), 10)
        advanced_body += preview_table(_read_csv(config.TENSORFLOW_GRAD_CAM_PATH), 10)

    tabs = tab_links(
        current_view,
        [
            ("overview", "Overview", "/?view=overview"),
            ("evidence", "Evidence", "/?view=evidence"),
            ("diagnostics", "Diagnostics", "/?view=diagnostics"),
            ("data", "Data", "/?view=data"),
        ],
    )
    confidence_table = project_predictions if not project_predictions.empty else pd.DataFrame(rows) if fallback_predictions else pd.DataFrame()
    overview_story = article_card(
        "Prediction story",
        key_value_list(
            [
                ("Best model", report.get("best_model", "n/a")),
                ("Selection metric", report.get("selection_metric", "f1_macro")),
                ("Split strategy", report.get("split_strategy", "unknown")),
                ("Dataset", report.get("dataset", "unknown")),
            ]
        ),
        eyebrow="Published local-first result",
        note="The overview keeps the classification result and evaluation context visible without loading every diagnostic artifact.",
    )
    confidence_bars = ""
    if not confidence_table.empty and "confidence" in confidence_table.columns:
        confidence_bars = bar_summary(
            [
                (str(row.label), float(row.confidence), "Confidence")
                for row in confidence_table.head(4).itertuples()
            ],
            title="Top candidate labels",
            max_value=1.0,
        )

    if current_view == "evidence":
        content = raw_html('<div class="split">') + section(
            "Evaluation evidence",
            preview_table(_read_csv(config.MODEL_COMPARISON_PATH), 10) + preview_table(_read_csv(config.FEATURE_IMPORTANCE_PATH), 12) + preview_table(_read_csv(config.PER_CLASS_METRICS_PATH), 12),
        ) + section(
            "Class support snapshot",
            preview_table(_read_csv(config.CLASS_BALANCE_PATH), 12) + preview_table(_read_csv(config.SUPPORT_DELTA_PATH), 12),
        ) + raw_html("</div>")
    elif current_view == "diagnostics":
        content = raw_html('<div class="split">') + section(
            "Error analysis",
            preview_table(_read_csv(config.CONFUSION_MATRIX_PATH), 12)
            + preview_table(_read_csv(config.ERROR_TAXONOMY_PATH), 12)
            + preview_table(_read_csv(config.TOP_CONFUSION_PAIRS_PATH), 12)
            + media_cards(diag_cards),
        ) + section("Advanced backend artifacts", advanced_body) + raw_html("</div>")
    elif current_view == "data":
        content = section("Saved diagnostics", preview_table(_read_csv(config.MISCLASSIFIED_EXAMPLES_PATH), 12))
    else:
        content = raw_html('<div class="split">') + panel("Upload + classify", upload_body) + panel(
            "Evaluation summary",
            overview_story + confidence_bars + preview_table(_read_csv(config.MODEL_COMPARISON_PATH), 6),
        ) + raw_html("</div>")

    return "".join(
        [
            hero(
                "Computer Vision",
                "Waste Image Classification",
                "Real waste-dataset classifier with local-first features, split-aware evaluation, and visual error analysis on a plain Python HTML UI.",
                badges=[
                    "TrashNet split-aware evaluation",
                    "Local-first classifier",
                    "Nearest exemplars",
                    "TensorFlow opt-in available",
                ],
            ),
            metric_grid(
                [
                    ("Accuracy", f"{float(metrics.get('accuracy', 0)):.3f}", "Published local-first result"),
                    ("Balanced accuracy", f"{float(metrics.get('balanced_accuracy', 0)):.3f}", "Class-aware quality"),
                    ("F1 macro", f"{float(metrics.get('f1_macro', 0)):.3f}", "Selection metric"),
                    ("F1 weighted", f"{float(metrics.get('f1_weighted', 0)):.3f}", "Overall support-weighted score"),
                ]
            ),
            message("warning", str(report.get("ceiling_note", "The current local-first metrics are the honest published story."))) if report.get("ceiling_reached") else message("success", str(report.get("ceiling_note", "The local-first run materially improved the prior honest baseline."))),
            tabs,
            content,
        ]
    )


def main() -> None:
    serve_app(title="Image Classification App", render=render_request, allowed_roots=[ROOT_DIR], default_port=8620)


if __name__ == "__main__":
    main()
