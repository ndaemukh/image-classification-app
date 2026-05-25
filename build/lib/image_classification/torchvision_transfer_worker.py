from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import torch
from torchvision.models import ResNet18_Weights, resnet18

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score
from sklearn.svm import LinearSVC


def _metrics(y_true: list[str], predictions: list[str]) -> dict[str, float]:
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


def _collect_rows(split_dir: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
        for image_path in sorted(class_dir.glob("*")):
            if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            rows.append({"image_path": str(image_path), "class_name": class_dir.name})
    return rows


def _load_feature_extractor():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()
    return model, weights.transforms()


def _extract_embeddings(file_paths: list[str]) -> np.ndarray:
    import torch

    model, preprocess = _load_feature_extractor()
    embeddings: list[np.ndarray] = []
    batch_size = 16
    with torch.no_grad():
        for start in range(0, len(file_paths), batch_size):
            batch_files = file_paths[start : start + batch_size]
            batch = torch.stack([preprocess(Image.open(path).convert("RGB")) for path in batch_files])
            vectors = model(batch).cpu().numpy()
            embeddings.append(vectors)
    return np.vstack(embeddings)


def _candidate_models():
    return {
        "logistic_regression": LogisticRegression(max_iter=2500, class_weight="balanced", random_state=42),
        "calibrated_linear_svc": CalibratedClassifierCV(
            estimator=LinearSVC(C=1.2, class_weight="balanced", dual="auto", max_iter=5000, random_state=42),
            method="sigmoid",
            cv=3,
        ),
        "random_forest": RandomForestClassifier(n_estimators=320, min_samples_leaf=2, class_weight="balanced", random_state=42),
    }


def run(
    train_dir: Path,
    validation_dir: Path,
    test_dir: Path,
    report_path: Path,
    predictions_path: Path,
    gradcam_path: Path,
    model_artifact_path: Path,
    local_reference_f1_macro: float,
    promotion_delta: float,
) -> dict[str, object]:
    train_rows = _collect_rows(train_dir)
    validation_rows = _collect_rows(validation_dir)
    test_rows = _collect_rows(test_dir)
    if not train_rows or not validation_rows or not test_rows:
        raise RuntimeError("missing split data for torchvision transfer backend")

    x_train = _extract_embeddings([row["image_path"] for row in train_rows])
    x_validation = _extract_embeddings([row["image_path"] for row in validation_rows])
    x_test = _extract_embeddings([row["image_path"] for row in test_rows])
    y_train = [row["class_name"] for row in train_rows]
    y_validation = [row["class_name"] for row in validation_rows]
    y_test = [row["class_name"] for row in test_rows]

    best_model = None
    best_name = ""
    best_val = None
    for name, model in _candidate_models().items():
        model.fit(x_train, y_train)
        validation_predictions = model.predict(x_validation).tolist()
        metrics = _metrics(y_validation, validation_predictions)
        score = (metrics["f1_macro"], metrics["accuracy"])
        if best_val is None or score > best_val:
            best_val = score
            best_model = model
            best_name = name

    if best_model is None:
        raise RuntimeError("no torchvision transfer candidate completed")

    predictions = best_model.predict(x_test).tolist()
    if hasattr(best_model, "predict_proba"):
        confidence = best_model.predict_proba(x_test).max(axis=1)
    else:
        confidence = np.ones(len(predictions), dtype=float)
    metrics = _metrics(y_test, predictions)
    promotable = float(metrics["f1_macro"]) >= float(local_reference_f1_macro) + float(promotion_delta)

    prediction_frame = pd.DataFrame(
        {
            "image_path": [row["image_path"] for row in test_rows],
            "actual_class": y_test,
            "predicted_class": predictions,
            "confidence": confidence,
            "correct_prediction": np.asarray(y_test) == np.asarray(predictions),
        }
    )
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_frame.to_csv(predictions_path, index=False)

    gradcam_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "status": "unavailable",
                "available": False,
                "method": "grad_cam",
                "note": "Grad-CAM was skipped because the optional transfer backend used torchvision embeddings rather than a fine-tuned TensorFlow CNN.",
            }
        ]
    ).to_csv(gradcam_path, index=False)

    model_artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_model, "backend": "torchvision_resnet18_embeddings"}, model_artifact_path)
    report = {
        "project": "Image Classification App",
        "run_name": "torchvision_transfer_learning",
        "created_at": pd.Timestamp.utcnow().isoformat(),
        "status": "completed",
        "backend": "torchvision_resnet18_embeddings",
        "best_model": best_name,
        "validation_f1_macro": float(best_val[0]),
        "metrics": metrics,
        "promotable": bool(promotable),
        "local_reference_f1_macro": float(local_reference_f1_macro),
        "promotion_threshold": float(local_reference_f1_macro) + float(promotion_delta),
        "grad_cam_examples": 0,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str]) -> int:
    if len(argv) != 10:
        print(json.dumps({"status": "error", "reason": "invalid arguments"}))
        return 1
    payload = run(
        Path(argv[1]),
        Path(argv[2]),
        Path(argv[3]),
        Path(argv[4]),
        Path(argv[5]),
        Path(argv[6]),
        Path(argv[7]),
        float(argv[8]),
        float(argv[9]),
    )
    print(json.dumps(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
