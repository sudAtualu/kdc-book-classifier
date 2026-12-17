"""교차검증 평가와 임계값 시뮬레이션."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score
from sklearn.model_selection import StratifiedKFold

from .model import TEXT_COLUMNS, build_model


def align_proba(proba: np.ndarray, model_classes, classes) -> np.ndarray:
    """모델의 classes_ 순서가 달라도 전체 classes 순서로 확률 열을 맞춘다."""
    classes = np.asarray(classes)
    out = np.zeros((proba.shape[0], len(classes)), dtype=float)
    for j, c in enumerate(model_classes):
        out[:, np.searchsorted(classes, c)] = proba[:, j]
    return out


def score(y_true, proba, classes) -> dict:
    classes = np.asarray(classes)
    pred = classes[proba.argmax(1)]
    return {"accuracy": accuracy_score(y_true, pred),
            "macro_f1": f1_score(y_true, pred, average="macro"),
            "top2": top_k_accuracy_score(y_true, proba, k=2, labels=classes)}


def cross_validate(data: pd.DataFrame, model_name: str = "linear_svm", columns=TEXT_COLUMNS,
                   n_splits: int = 5, seed: int = 42, verbose: bool = True):
    """층화 K-fold out-of-fold 예측.

    Returns
    -------
    oof : (n, n_classes) 확률 행렬 (모든 행이 한 번씩 검증 fold에 들어감)
    fold_scores : fold별 accuracy / macro_f1 / top2
    classes : 클래스 순서
    """
    X = data[list(TEXT_COLUMNS)]
    y = data["kdc"].to_numpy()
    classes = np.sort(np.unique(y))
    oof = np.zeros((len(y), len(classes)))
    rows = []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for k, (tr, te) in enumerate(skf.split(X, y), 1):
        t0 = time.time()
        model = build_model(model_name, columns, seed=seed)
        model.fit(X.iloc[tr], y[tr])
        proba = align_proba(model.predict_proba(X.iloc[te]), model.classes_, classes)
        oof[te] = proba
        rows.append({"fold": k, **score(y[te], proba, classes), "sec": round(time.time() - t0, 1)})
        if verbose:
            r = rows[-1]
            print(f"  fold {k}: acc {r['accuracy']:.3f} | macro-F1 {r['macro_f1']:.3f} | "
                  f"top-2 {r['top2']:.3f} | {r['sec']}s")
    return oof, pd.DataFrame(rows), classes


def simulate_thresholds(y_true, proba, classes, thresholds=None) -> pd.DataFrame:
    """확신도 임계값별로 자동 처리 비율·정확도와 사서 검토 건수를 계산한다.

    확신도(1위 확률) ≥ 임계값 → 자동 분류, 아니면 사서 검토(1·2위 후보 제시).
    """
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.arange(0.50, 0.96, 0.05)]
    y_true = np.asarray(y_true)
    classes = np.asarray(classes)
    conf = proba.max(1)
    pred = classes[proba.argmax(1)]
    top2 = classes[np.argsort(-proba, axis=1)[:, :2]]
    hit2 = (top2 == y_true[:, None]).any(1)
    rows = []
    for t in thresholds:
        auto = conf >= t
        review = ~auto
        rows.append({
            "threshold": t,
            "auto_share": float(auto.mean()),
            "auto_accuracy": float((pred[auto] == y_true[auto]).mean()) if auto.any() else np.nan,
            "auto_errors": int(((pred != y_true) & auto).sum()),
            "review_count": int(review.sum()),
            "review_top2_hit": float(hit2[review].mean()) if review.any() else np.nan,
        })
    return pd.DataFrame(rows)


def calibration_table(y_true, proba, classes, n_bins: int = 10) -> pd.DataFrame:
    """확신도 구간별 평균 확신도와 실제 정확도 ('80% 확신'이 실제로 80% 맞는지)"""
    classes = np.asarray(classes)
    conf = proba.max(1)
    correct = classes[proba.argmax(1)] == np.asarray(y_true)
    bins = pd.cut(conf, bins=np.linspace(0, 1, n_bins + 1), include_lowest=True)
    return (pd.DataFrame({"bin": bins, "confidence": conf, "correct": correct})
            .groupby("bin", observed=True)
            .agg(n=("correct", "size"), mean_confidence=("confidence", "mean"), accuracy=("correct", "mean")))
