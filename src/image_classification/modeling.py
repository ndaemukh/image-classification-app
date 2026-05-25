from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC

from . import config
from .features import build_features
from .util import append_jsonl, read_csv, utc_now_iso, write_csv, write_json


def _tensorflow_opt_in_enabled() -> bool:
    return os.getenv("IMAGE_CLASSIFICATION_USE_TENSORFLOW", "").strip().lower() in {"1", "true", "yes"}


def _split_features_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    if config.TARGET_COLUMN not in frame.columns:
        raise ValueError(f"Missing target column: {config.TARGET_COLUMN}")
    x = frame.drop(columns=[config.TARGET_COLUMN])
    x = x.drop(columns=[column for column in ["row_id", *config.ID_COLUMNS, "source_variant"] if column in x], errors="ignore")
    y = frame[config.TARGET_COLUMN]
    return x, y


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _preprocessor(x: pd.DataFrame) -> ColumnTransformer:
    numeric = x.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [column for column in x.columns if column not in numeric]
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric),
            ("categorical", _one_hot_encoder(), categorical),
        ],
        remainder="drop",
    )


def _candidates() -> dict[str, object]:
    return {
        "extra_trees": ExtraTreesClassifier(n_estimators=420, min_samples_leaf=1, random_state=42, class_weight="balanced"),
        "calibrated_linear_svc": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.2, class_weight="balanced", dual="auto", max_iter=5000, random_state=42),
            method="sigmoid",
            cv=3,
        ),
        "random_forest": RandomForestClassifier(n_estimators=320, min_samples_leaf=2, random_state=42, class_weight="balanced"),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_depth=8,
            learning_rate=0.05,
            max_iter=260,
            random_state=42,
        ),
    }


def _metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "precision_macro": float(precision_score(y_true, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "precision_weighted": float(precision_score(y_true, predictions, average="weighted", zero_division=0)),
        "recall_weighted": float(recall_score(y_true, predictions, average="weighted", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, predictions, average="weighted", zero_division=0)),
    }


def _feature_importance(model: Pipeline) -> pd.DataFrame:
    names = model.named_steps["preprocess"].get_feature_names_out()
    estimator = model.named_steps["model"]
    if hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_).mean(axis=0)
    elif hasattr(estimator, "calibrated_classifiers_"):
        coefficient_rows: list[np.ndarray] = []
        for calibrated in estimator.calibrated_classifiers_:
            base_estimator = getattr(calibrated, "estimator", None)
            if base_estimator is not None and hasattr(base_estimator, "coef_"):
                coefficient_rows.append(np.abs(base_estimator.coef_).mean(axis=0))
        values = np.mean(coefficient_rows, axis=0) if coefficient_rows else np.zeros(len(names))
    else:
        values = np.zeros(len(names))
    return pd.DataFrame({"feature": names, "importance": values}).sort_values("importance", ascending=False)


def _write_grad_cam_status() -> None:
    output = pd.DataFrame(
        [
            {
                "status": "optional_tensorflow_path_not_trained",
                "available": False,
                "method": "grad_cam",
                "note": "Grad-CAM stays disabled until a dedicated TensorFlow transfer model is trained with IMAGE_CLASSIFICATION_USE_TENSORFLOW=1.",
            }
        ]
    )
    write_csv(output, config.GRAD_CAM_OUTPUTS_PATH)


def _split_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    split_values = frame.get("split")
    if split_values is not None:
        normalized = split_values.astype(str).str.lower().str.strip()
        required = {"train", "validation", "test"}
        if required.issubset(set(normalized.unique())):
            train_frame = frame.loc[normalized == "train"].copy()
            validation_frame = frame.loc[normalized == "validation"].copy()
            test_frame = frame.loc[normalized == "test"].copy()
            if not train_frame.empty and not validation_frame.empty and not test_frame.empty:
                return train_frame, validation_frame, test_frame, "predefined_dataset_splits"

    y = frame[config.TARGET_COLUMN]
    stratify = y if y.value_counts().min() >= 3 else None
    train_frame, test_frame = train_test_split(frame, test_size=0.2, random_state=42, stratify=stratify)
    train_y = train_frame[config.TARGET_COLUMN]
    stratify_train = train_y if train_y.value_counts().min() >= 2 else None
    train_frame, validation_frame = train_test_split(train_frame, test_size=0.25, random_state=42, stratify=stratify_train)
    return train_frame.copy(), validation_frame.copy(), test_frame.copy(), "stratified_random_split"


def _prepare_dataset(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    x, y = _split_features_target(frame)
    return x, y.astype(str)


def _build_pipeline(estimator: object, x_train: pd.DataFrame) -> Pipeline:
    return Pipeline(steps=[("preprocess", _preprocessor(x_train)), ("model", estimator)])


def _prediction_confidence(model: Pipeline, x: pd.DataFrame) -> np.ndarray:
    estimator = model.named_steps["model"] if hasattr(model, "named_steps") else model
    if hasattr(model, "predict_proba") or hasattr(estimator, "predict_proba"):
        probabilities = model.predict_proba(x)
        return probabilities.max(axis=1)
    return np.ones(len(x), dtype=float)


def _attach_nearest_exemplars(prediction_frame: pd.DataFrame, reference_frame: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    if prediction_frame.empty or reference_frame.empty:
        output = prediction_frame.copy()
        output["nearest_exemplar_path"] = ""
        output["nearest_exemplar_label"] = ""
        output["nearest_exemplar_distance"] = 0.0
        return output

    reference_x, reference_y = _prepare_dataset(reference_frame)
    prediction_x, _ = _prepare_dataset(prediction_frame)
    reference_matrix = np.asarray(model.named_steps["preprocess"].transform(reference_x))
    prediction_matrix = np.asarray(model.named_steps["preprocess"].transform(prediction_x))

    output = prediction_frame.copy()
    nearest_paths: list[str] = []
    nearest_labels: list[str] = []
    nearest_distances: list[float] = []
    for row, vector in zip(output.itertuples(index=False), prediction_matrix):
        predicted_label = str(getattr(row, "prediction"))
        mask = reference_y == predicted_label
        candidate_matrix = reference_matrix[mask.to_numpy()] if mask.any() else reference_matrix
        candidate_rows = reference_frame.loc[mask.to_numpy()].reset_index(drop=True) if mask.any() else reference_frame.reset_index(drop=True)
        distances = np.linalg.norm(candidate_matrix - vector, axis=1)
        nearest_index = int(distances.argmin())
        nearest_row = candidate_rows.iloc[nearest_index]
        nearest_paths.append(str(nearest_row.get("image_path", "")))
        nearest_labels.append(str(nearest_row.get(config.TARGET_COLUMN, "")))
        nearest_distances.append(float(distances[nearest_index]))
    output["nearest_exemplar_path"] = nearest_paths
    output["nearest_exemplar_label"] = nearest_labels
    output["nearest_exemplar_distance"] = nearest_distances
    return output


def _observed_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if "source_variant" not in frame.columns:
        return frame.copy()
    return frame.loc[frame["source_variant"].fillna("original").astype(str) == "original"].copy()


def _class_balance(frame: pd.DataFrame) -> pd.DataFrame:
    output = _observed_rows(frame)
    output["split"] = output.get("split", "unknown").astype(str)
    balance = output.groupby(["split", config.TARGET_COLUMN], as_index=False).size().rename(columns={"size": "rows"})
    balance["share_within_split"] = balance.groupby("split")["rows"].transform(lambda values: values / max(values.sum(), 1))
    return balance.sort_values(["split", config.TARGET_COLUMN]).reset_index(drop=True)


def _support_deltas(balance: pd.DataFrame) -> pd.DataFrame:
    train_reference = (
        balance.loc[balance["split"] == "train", [config.TARGET_COLUMN, "rows", "share_within_split"]]
        .rename(columns={"rows": "train_rows", "share_within_split": "train_share"})
    )
    merged = balance.merge(train_reference, on=config.TARGET_COLUMN, how="left")
    merged["row_delta_vs_train"] = merged["rows"] - merged["train_rows"].fillna(0)
    merged["share_delta_vs_train"] = merged["share_within_split"] - merged["train_share"].fillna(0.0)
    return merged.rename(columns={config.TARGET_COLUMN: "class_name"}).sort_values(["split", "class_name"]).reset_index(drop=True)


def _error_taxonomy(predictions_with_exemplars: pd.DataFrame) -> pd.DataFrame:
    errors = predictions_with_exemplars.loc[~predictions_with_exemplars["correct_prediction"]].copy()
    if errors.empty:
        return pd.DataFrame(
            [
                {
                    "actual_class": "none",
                    "predicted_class": "none",
                    "count": 0,
                    "mean_confidence": 0.0,
                    "mean_exemplar_distance": 0.0,
                }
            ]
        )
    taxonomy = (
        errors.groupby([config.TARGET_COLUMN, "prediction"], as_index=False)
        .agg(
            count=("prediction", "size"),
            mean_confidence=("confidence", "mean"),
            mean_exemplar_distance=("nearest_exemplar_distance", "mean"),
        )
        .rename(columns={config.TARGET_COLUMN: "actual_class", "prediction": "predicted_class"})
        .sort_values(["count", "mean_confidence"], ascending=[False, False])
        .reset_index(drop=True)
    )
    taxonomy["pair_rank"] = range(1, len(taxonomy) + 1)
    return taxonomy


def _calibration_report(y_true: pd.Series, predictions: np.ndarray, probabilities: np.ndarray) -> pd.DataFrame:
    labels = sorted(pd.Series(y_true).astype(str).unique())
    frame = pd.DataFrame(
        {
            "actual": pd.Series(y_true).astype(str).to_numpy(),
            "prediction": pd.Series(predictions).astype(str),
            "confidence": probabilities,
        }
    )
    frame["correct"] = frame["actual"] == frame["prediction"]
    frame["confidence_bin"] = pd.cut(
        frame["confidence"],
        bins=np.linspace(0, 1, 6),
        include_lowest=True,
        duplicates="drop",
    ).astype(str)
    rows = (
        frame.groupby("confidence_bin", as_index=False)
        .agg(
            samples=("correct", "size"),
            mean_confidence=("confidence", "mean"),
            empirical_accuracy=("correct", "mean"),
        )
        .sort_values("confidence_bin")
        .reset_index(drop=True)
    )
    multiclass_probability = np.where(frame["correct"], frame["confidence"], 1 - frame["confidence"])
    rows["brier_like_score"] = float(
        brier_score_loss(np.ones(len(multiclass_probability)), multiclass_probability)
    ) if len(multiclass_probability) else 0.0
    rows["label_count"] = len(labels)
    return rows


def _optional_tensorflow_skip(reason: str, local_report: dict) -> dict:
    payload = {
        "project": config.PROJECT_NAME,
        "run_name": "tensorflow_transfer_learning",
        "created_at": utc_now_iso(),
        "status": "skipped",
        "reason": reason,
        "promotable": False,
        "local_reference_f1_macro": float(local_report["metrics"]["f1_macro"]),
    }
    write_json(payload, config.TENSORFLOW_MODEL_REPORT_PATH)
    return payload


def _torchvision_worker_path() -> Path:
    return Path(__file__).with_name("torchvision_transfer_worker.py")


def _maybe_train_torchvision_transfer_model(local_report: dict, reason: str) -> dict:
    command = [
        os.getenv("PYTHON", "python"),
        str(_torchvision_worker_path()),
        str(config.WASTE_TRAIN_DIR),
        str(config.WASTE_VALIDATION_DIR),
        str(config.WASTE_TEST_DIR),
        str(config.TENSORFLOW_MODEL_REPORT_PATH),
        str(config.TENSORFLOW_PREDICTIONS_PATH),
        str(config.TENSORFLOW_GRAD_CAM_PATH),
        str(config.TENSORFLOW_MODEL_ARTIFACT_PATH),
        str(local_report["metrics"]["f1_macro"]),
        str(config.LOCAL_FIRST_IMPROVEMENT_TARGET),
    ]
    environment = os.environ.copy()
    environment.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
            env=environment,
            timeout=1800,
        )
    except Exception as exc:
        return _optional_tensorflow_skip(f"{reason}; torchvision fallback failed to start: {exc}", local_report)
    if completed.returncode != 0:
        stderr = completed.stderr.strip() or completed.stdout.strip()
        return _optional_tensorflow_skip(f"{reason}; torchvision fallback failed: {stderr}", local_report)
    try:
        payload = json.loads(completed.stdout.strip())
    except json.JSONDecodeError as exc:
        return _optional_tensorflow_skip(f"{reason}; torchvision fallback returned invalid JSON: {exc}", local_report)
    return payload


def _collect_dataset_rows(dataset, file_paths: list[str], class_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    images: list[np.ndarray] = []
    labels: list[int] = []
    index = 0
    for batch_images, batch_labels in dataset:
        images.append(batch_images.numpy())
        labels.extend(np.argmax(batch_labels.numpy(), axis=1).tolist())
        index += len(batch_images)
        if index >= len(file_paths):
            break
    return np.concatenate(images, axis=0), np.asarray(labels[: len(file_paths)], dtype=int)


def _gradcam_heatmap(model, image_batch, last_conv_layer_name: str):
    import tensorflow as tf

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output],
    )
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(image_batch)
        class_index = tf.argmax(predictions[0])
        target = predictions[:, class_index]
    grads = tape.gradient(target, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_output = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_output * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0) / tf.maximum(tf.reduce_max(heatmap), tf.keras.backend.epsilon())
    return heatmap.numpy()


def _save_gradcam_overlay(model, image_path: str, output_path: Path, image_size: tuple[int, int], last_conv_layer_name: str) -> None:
    import tensorflow as tf

    image = Image.open(image_path).convert("RGB")
    resized = image.resize(image_size)
    array = tf.keras.utils.img_to_array(resized)
    batch = np.expand_dims(array, axis=0)
    heatmap = _gradcam_heatmap(model, batch, last_conv_layer_name)
    heatmap_image = Image.fromarray(np.uint8(np.clip(heatmap * 255, 0, 255))).resize(image.size)
    heatmap_rgb = Image.merge("RGB", (heatmap_image, Image.new("L", image.size, 48), Image.new("L", image.size, 0)))
    overlay = Image.blend(image, heatmap_rgb, alpha=0.38)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(output_path)


def _maybe_train_tensorflow_transfer_model(local_report: dict) -> dict:
    if not _tensorflow_opt_in_enabled():
        return {}
    if not all(path.exists() and any(path.rglob("*")) for path in [config.WASTE_TRAIN_DIR, config.WASTE_VALIDATION_DIR, config.WASTE_TEST_DIR]):
        return _optional_tensorflow_skip("waste image folders are not available for transfer learning", local_report)
    try:
        import tensorflow as tf
    except Exception as exc:  # pragma: no cover - opt-in dependency path
        return _maybe_train_torchvision_transfer_model(local_report, f"tensorflow unavailable: {exc}")
    try:  # pragma: no cover - runtime validation for optional dependency path
        tf.constant(0)
    except Exception as exc:
        return _maybe_train_torchvision_transfer_model(local_report, f"tensorflow runtime unavailable: {exc}")

    image_size = (160, 160)
    batch_size = 16
    train_raw = tf.keras.utils.image_dataset_from_directory(
        config.WASTE_TRAIN_DIR,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=True,
        seed=42,
    )
    validation_raw = tf.keras.utils.image_dataset_from_directory(
        config.WASTE_VALIDATION_DIR,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )
    test_raw = tf.keras.utils.image_dataset_from_directory(
        config.WASTE_TEST_DIR,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
        shuffle=False,
    )
    class_names = list(train_raw.class_names)
    if not class_names:
        return _optional_tensorflow_skip("no classes were discovered for transfer learning", local_report)

    autotune = tf.data.AUTOTUNE
    train_ds = train_raw.prefetch(autotune)
    validation_ds = validation_raw.prefetch(autotune)
    test_ds = test_raw.prefetch(autotune)

    preprocess_input = tf.keras.applications.mobilenet_v2.preprocess_input

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(image_size[0], image_size[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False
    inputs = tf.keras.Input(shape=(image_size[0], image_size[1], 3))
    x = tf.keras.layers.RandomFlip("horizontal")(inputs)
    x = tf.keras.layers.RandomRotation(0.05)(x)
    x = tf.keras.layers.RandomContrast(0.1)(x)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="categorical_crossentropy", metrics=["accuracy"])

    validation_labels = np.concatenate([np.argmax(batch_labels.numpy(), axis=1) for _, batch_labels in validation_raw], axis=0)

    class ValidationMacroF1(tf.keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.best_f1 = -1.0
            self.best_epoch = 0
            self.best_weights = None
            self.wait = 0

        def on_epoch_end(self, epoch, logs=None) -> None:
            probabilities = self.model.predict(validation_ds, verbose=0)
            predictions = probabilities.argmax(axis=1)
            score = float(f1_score(validation_labels, predictions, average="macro", zero_division=0))
            self.model.history.history.setdefault("val_f1_macro", []).append(score)
            if score > self.best_f1 + 1e-4:
                self.best_f1 = score
                self.best_epoch = epoch + 1
                self.best_weights = self.model.get_weights()
                self.wait = 0
            else:
                self.wait += 1
                if self.wait >= 2:
                    self.model.stop_training = True

    validation_callback = ValidationMacroF1()
    model.fit(train_ds, validation_data=validation_ds, epochs=6, verbose=0, callbacks=[validation_callback])
    if validation_callback.best_weights is not None:
        model.set_weights(validation_callback.best_weights)
    config.TENSORFLOW_GRAD_CAM_DIR.mkdir(parents=True, exist_ok=True)
    model.save(config.TENSORFLOW_MODEL_ARTIFACT_PATH, overwrite=True)

    test_file_paths = list(getattr(test_raw, "file_paths", []))
    test_images, test_labels = _collect_dataset_rows(test_raw, test_file_paths, class_names)
    test_probabilities = model.predict(test_ds, verbose=0)
    test_predictions = test_probabilities.argmax(axis=1)
    actual_labels = [class_names[index] for index in test_labels]
    predicted_labels = [class_names[index] for index in test_predictions]
    confidence = test_probabilities.max(axis=1)
    metrics = _metrics(pd.Series(actual_labels), np.asarray(predicted_labels))
    promotable = float(metrics["f1_macro"]) >= float(local_report["metrics"]["f1_macro"]) + config.LOCAL_FIRST_IMPROVEMENT_TARGET

    prediction_frame = pd.DataFrame(
        {
            "image_path": test_file_paths,
            "actual_class": actual_labels,
            "predicted_class": predicted_labels,
            "confidence": confidence,
            "correct_prediction": np.asarray(actual_labels) == np.asarray(predicted_labels),
        }
    )
    write_csv(prediction_frame, config.TENSORFLOW_PREDICTIONS_PATH)

    correct_rows = prediction_frame.loc[prediction_frame["correct_prediction"]].sort_values("confidence", ascending=False).head(6)
    incorrect_rows = prediction_frame.loc[~prediction_frame["correct_prediction"]].sort_values("confidence", ascending=False).head(6)
    gradcam_rows: list[dict] = []
    last_conv_layer_name = "Conv_1"
    for category, rows in [("correct", correct_rows), ("incorrect", incorrect_rows)]:
        for index, row in enumerate(rows.itertuples(index=False), start=1):
            output_path = config.TENSORFLOW_GRAD_CAM_DIR / f"{category}-{index:02d}.png"
            try:
                _save_gradcam_overlay(model, str(row.image_path), output_path, image_size, last_conv_layer_name)
            except Exception:
                continue
            gradcam_rows.append(
                {
                    "category": category,
                    "image_path": str(row.image_path),
                    "actual_class": row.actual_class,
                    "predicted_class": row.predicted_class,
                    "confidence": float(row.confidence),
                    "gradcam_path": str(output_path),
                }
            )
    gradcam_frame = pd.DataFrame(gradcam_rows)
    if gradcam_frame.empty:
        gradcam_frame = pd.DataFrame(
            [
                {
                    "category": "none",
                    "image_path": "",
                    "actual_class": "",
                    "predicted_class": "",
                    "confidence": 0.0,
                    "gradcam_path": "",
                }
            ]
        )
    write_csv(gradcam_frame, config.TENSORFLOW_GRAD_CAM_PATH)

    report = {
        "project": config.PROJECT_NAME,
        "run_name": "tensorflow_transfer_learning",
        "created_at": utc_now_iso(),
        "status": "completed",
        "best_epoch": int(validation_callback.best_epoch),
        "validation_f1_macro": float(validation_callback.best_f1),
        "metrics": metrics,
        "promotable": bool(promotable),
        "local_reference_f1_macro": float(local_report["metrics"]["f1_macro"]),
        "promotion_threshold": float(local_report["metrics"]["f1_macro"]) + config.LOCAL_FIRST_IMPROVEMENT_TARGET,
        "grad_cam_examples": int(len(gradcam_rows)),
    }
    write_json(report, config.TENSORFLOW_MODEL_REPORT_PATH)
    return report


def train_model(run_name: str = "baseline") -> dict:
    frame = read_csv(config.FEATURES_PATH) if config.FEATURES_PATH.exists() else build_features()
    train_frame, validation_frame, test_frame, split_strategy = _split_frame(frame)
    balance = _class_balance(frame)
    write_csv(balance, config.CLASS_BALANCE_PATH)
    write_csv(_support_deltas(balance), config.SUPPORT_DELTA_PATH)

    train_observed = _observed_rows(train_frame)
    validation_observed = _observed_rows(validation_frame)
    test_observed = _observed_rows(test_frame)

    x_train, y_train = _prepare_dataset(train_frame)
    x_validation, y_validation = _prepare_dataset(validation_observed)
    x_test, y_test = _prepare_dataset(test_observed)

    comparison_rows = []
    for name, estimator in _candidates().items():
        candidate_model = _build_pipeline(clone(estimator), x_train)
        candidate_model.fit(x_train, y_train)
        predictions = candidate_model.predict(x_validation).astype(str)
        comparison_rows.append(
            {
                "model": name,
                "evaluation_split": "validation",
                "train_rows": int(len(train_frame)),
                "validation_rows": int(len(validation_observed)),
                **_metrics(y_validation, predictions),
            }
        )

    comparison = pd.DataFrame(comparison_rows).sort_values(["f1_macro", "accuracy"], ascending=False).reset_index(drop=True)
    comparison["selection_rank"] = range(1, len(comparison) + 1)
    best_name = str(comparison.iloc[0]["model"])

    reference_frame = pd.concat([train_frame, validation_frame], ignore_index=True)
    observed_reference = _observed_rows(pd.concat([train_observed, validation_observed], ignore_index=True))
    x_reference, y_reference = _prepare_dataset(reference_frame)
    best_model = _build_pipeline(clone(_candidates()[best_name]), x_reference)
    best_model.fit(x_reference, y_reference)
    predictions = best_model.predict(x_test).astype(str)
    probabilities = _prediction_confidence(best_model, x_test)

    prediction_frame = test_observed.copy()
    prediction_frame[config.TARGET_COLUMN] = prediction_frame[config.TARGET_COLUMN].astype(str)
    prediction_frame["prediction"] = predictions
    prediction_frame["confidence"] = probabilities
    prediction_frame["correct_prediction"] = prediction_frame[config.TARGET_COLUMN] == prediction_frame["prediction"]
    prediction_frame["selection_split_strategy"] = split_strategy
    predictions_with_exemplars = _attach_nearest_exemplars(prediction_frame, observed_reference, best_model)
    write_csv(predictions_with_exemplars, config.PREDICTIONS_PATH)
    write_csv(predictions_with_exemplars, config.NEAREST_EXEMPLARS_PATH)

    error_taxonomy = _error_taxonomy(predictions_with_exemplars)
    write_csv(error_taxonomy, config.ERROR_TAXONOMY_PATH)
    write_csv(error_taxonomy.head(10), config.TOP_CONFUSION_PAIRS_PATH)
    write_csv(_calibration_report(y_test, predictions, probabilities), config.CALIBRATION_REPORT_PATH)

    labels = sorted(frame[config.TARGET_COLUMN].astype(str).unique())
    matrix = confusion_matrix(y_test.astype(str), pd.Series(predictions).astype(str), labels=labels)
    write_csv(
        pd.DataFrame(matrix, index=[f"actual_{label}" for label in labels], columns=[f"predicted_{label}" for label in labels]),
        config.CONFUSION_MATRIX_PATH,
    )
    report_dict = classification_report(y_test, predictions, output_dict=True, zero_division=0)
    per_class = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "class_name"})
    write_csv(per_class, config.PER_CLASS_METRICS_PATH)
    write_csv(comparison, config.MODEL_COMPARISON_PATH)
    write_csv(_feature_importance(best_model), config.FEATURE_IMPORTANCE_PATH)

    diagnostics = predictions_with_exemplars.loc[~predictions_with_exemplars["correct_prediction"]].copy()
    if diagnostics.empty:
        diagnostics = predictions_with_exemplars.sort_values("confidence").head(12).copy()
        diagnostics["diagnostic_type"] = "low_confidence_review"
    else:
        diagnostics = diagnostics.sort_values("confidence").head(12).copy()
        diagnostics["diagnostic_type"] = "misclassification_review"
    write_csv(diagnostics, config.MISCLASSIFIED_EXAMPLES_PATH)
    _write_grad_cam_status()

    metrics = _metrics(y_test, predictions)
    improvement = float(metrics["f1_macro"]) - config.LOCAL_FIRST_REFERENCE_F1_MACRO
    ceiling_reached = improvement < config.LOCAL_FIRST_IMPROVEMENT_TARGET
    if ceiling_reached:
        ceiling_note = "The local-first handcrafted-feature path did not clear the +0.05 improvement target; transfer learning is the next justified step."
    else:
        ceiling_note = "The local-first handcrafted-feature path exceeded the +0.05 improvement target over the prior honest baseline."

    report = {
        "project": config.PROJECT_NAME,
        "run_name": run_name,
        "created_at": utc_now_iso(),
        "problem_type": config.PROBLEM_TYPE,
        "rows": int(len(frame)),
        "best_model": best_name,
        "metrics": metrics,
        "selection_metric": "f1_macro",
        "split_strategy": split_strategy,
        "validation_metrics": comparison.iloc[0].to_dict(),
        "test_rows": int(len(test_observed)),
        "observed_training_rows": int(len(train_observed)),
        "augmented_training_rows": int(len(train_frame)),
        "augmentation_strategy": "image_space_transforms_on_training_split",
        "tested_candidates": list(_candidates().keys()),
        "dataset": "waste_image_folders" if config.WASTE_RAW_DIR.exists() and any(config.WASTE_RAW_DIR.rglob("*.*")) else "sample_fallback",
        "reference_f1_macro": config.LOCAL_FIRST_REFERENCE_F1_MACRO,
        "improvement_target": config.LOCAL_FIRST_IMPROVEMENT_TARGET,
        "improvement_over_reference_f1_macro": improvement,
        "ceiling_reached": bool(ceiling_reached),
        "ceiling_note": ceiling_note,
        "tensorflow_transfer_learning_enabled": _tensorflow_opt_in_enabled(),
    }

    optional_report = _maybe_train_tensorflow_transfer_model(report)
    if optional_report:
        report["optional_tensorflow_report_path"] = str(config.TENSORFLOW_MODEL_REPORT_PATH)
        report["optional_tensorflow_promotable"] = bool(optional_report.get("promotable", False))
        if isinstance(optional_report.get("metrics"), dict):
            report["optional_tensorflow_f1_macro"] = float(optional_report["metrics"].get("f1_macro", 0.0))

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, config.MODEL_ARTIFACT_PATH)
    write_json(report, config.MODEL_REPORT_PATH)
    write_json(report, config.EVALUATION_REPORT_PATH)
    append_jsonl(report, config.RUNS_PATH)
    return report


if __name__ == "__main__":
    train_model()
