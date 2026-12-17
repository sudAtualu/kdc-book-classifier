"""학습된 모델을 저장·불러오고 한 권(또는 여러 권)을 분류한다."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn

from .data import clean_inputs
from .labels import KDC_NAMES
from .model import TEXT_COLUMNS, build_model

DEFAULT_THRESHOLD = 0.80


@dataclass
class Prediction:
    title: str
    top1: int
    top1_name: str
    top1_prob: float
    top2: int
    top2_name: str
    top2_prob: float
    auto: bool                      # True: 자동 분류, False: 사서 검토
    probabilities: dict = field(default_factory=dict)   # {"8 문학": 0.81, ...}

    @property
    def decision(self) -> str:
        return "자동 분류" if self.auto else "사서 검토 (1·2위 후보 제시)"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["decision"] = self.decision
        return d


class KDCClassifier:
    """KDC 대분류 추천기: 학습된 sklearn 파이프라인 + 메타데이터"""

    def __init__(self, pipeline, metadata: dict | None = None):
        self.pipeline = pipeline
        self.metadata = metadata or {}
        self.classes_ = np.asarray(pipeline.classes_)

    # ------------------------------------------------------------ 학습·저장
    @classmethod
    def fit(cls, data: pd.DataFrame, model_name: str = "linear_svm", seed: int = 42,
            metadata: dict | None = None) -> "KDCClassifier":
        """data: title/author/publisher(정리된 텍스트)와 kdc 라벨을 가진 DataFrame"""
        pipeline = build_model(model_name, TEXT_COLUMNS, seed=seed)
        pipeline.fit(data[list(TEXT_COLUMNS)], data["kdc"].to_numpy())
        meta = {"model": model_name, "n_train": int(len(data)),
                "class_counts": {int(k): int(v) for k, v in data["kdc"].value_counts().sort_index().items()},
                "sklearn_version": sklearn.__version__,
                "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        meta.update(metadata or {})
        return cls(pipeline, meta)

    def save(self, path: str) -> None:
        joblib.dump({"pipeline": self.pipeline, "metadata": self.metadata}, path, compress=3)

    @classmethod
    def load(cls, path: str) -> "KDCClassifier":
        obj = joblib.load(path)
        if isinstance(obj, dict) and "pipeline" in obj:
            return cls(obj["pipeline"], obj.get("metadata"))
        return cls(obj)  # 노트북에서 저장한 파이프라인 단독 파일도 지원

    # ------------------------------------------------------------ 예측
    def predict_proba(self, books: pd.DataFrame) -> np.ndarray:
        """books: title/author/publisher 원문 컬럼 (정리는 여기서 한다)"""
        cleaned = pd.DataFrame([clean_inputs(r.get("title", ""), r.get("author", ""), r.get("publisher", ""))
                                for r in books.to_dict("records")], columns=list(TEXT_COLUMNS))
        return self.pipeline.predict_proba(cleaned)

    def predict(self, title: str, author: str = "", publisher: str = "",
                threshold: float = DEFAULT_THRESHOLD) -> Prediction:
        if not str(title).strip():
            raise ValueError("제목은 비워 둘 수 없습니다.")
        proba = self.predict_proba(pd.DataFrame([{"title": title, "author": author, "publisher": publisher}]))[0]
        return self._to_prediction(title, proba, threshold)

    def predict_many(self, books: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
        """여러 권을 한 번에 분류해 표로 돌려준다 (컬럼: title, author, publisher)."""
        books = books.fillna("")
        proba = self.predict_proba(books)
        rows = [self._to_prediction(t, p, threshold).to_dict() for t, p in zip(books["title"], proba)]
        out = pd.DataFrame(rows).drop(columns="probabilities")
        return out[["title", "top1_name", "top1_prob", "top2_name", "top2_prob", "decision"]]

    def _to_prediction(self, title, proba, threshold) -> Prediction:
        order = np.argsort(-proba)
        c1, c2 = int(self.classes_[order[0]]), int(self.classes_[order[1]])
        return Prediction(
            title=str(title),
            top1=c1, top1_name=f"{c1} {KDC_NAMES[c1]}", top1_prob=round(float(proba[order[0]]), 4),
            top2=c2, top2_name=f"{c2} {KDC_NAMES[c2]}", top2_prob=round(float(proba[order[1]]), 4),
            auto=bool(proba[order[0]] >= threshold),
            probabilities={f"{int(c)} {KDC_NAMES[int(c)]}": round(float(p), 4)
                           for c, p in zip(self.classes_, proba)},
        )
