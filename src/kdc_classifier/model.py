"""특성 추출과 모델 정의.

열(제목·저자·출판사)마다 글자 n-gram TF-IDF를 따로 만들어 ColumnTransformer로 합친다.
형태소 분석기 없이도 한국어·영문 제목에 그대로 쓸 수 있다.
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

TEXT_COLUMNS = ("title", "author", "publisher")
MAX_FEATURES = {"title": 50_000, "author": 20_000, "publisher": 5_000}
MODEL_NAMES = ("linear_svm", "logreg", "naive_bayes", "random_forest", "hist_gb")


class AdaptiveSVD(TruncatedSVD):
    """특징 수보다 큰 차원을 요구하면 오류가 나므로 자동으로 줄이는 TruncatedSVD"""

    def fit_transform(self, X, y=None):
        self.n_components = int(min(self.n_components, X.shape[1] - 1))
        return super().fit_transform(X, y)

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self


def make_features(columns=TEXT_COLUMNS, ngram_range=(2, 4), min_df=2, max_features=None) -> ColumnTransformer:
    max_features = {**MAX_FEATURES, **(max_features or {})}
    transformers = []
    for col in columns:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram_range, min_df=min_df,
                              max_features=max_features.get(col, 20_000),
                              sublinear_tf=True, dtype=np.float32)
        transformers.append((col, vec, col))  # 열 이름을 문자열로 넘기면 1차원 텍스트가 전달된다
    return ColumnTransformer(transformers)


def build_model(name: str = "linear_svm", columns=TEXT_COLUMNS, seed: int = 42, **feature_kwargs) -> Pipeline:
    """이름으로 전체 파이프라인(특성 + 분류기)을 만든다.

    linear_svm   : 선형 SVM + 확률 보정(sigmoid). 실험에서 가장 좋았던 기본 모델
    logreg       : 로지스틱 회귀
    naive_bayes  : 다항 나이브 베이즈
    random_forest: 랜덤 포레스트 (느림)
    hist_gb      : SVD 차원 축소 + HistGradientBoosting
    """
    if name == "linear_svm":
        steps = [("clf", CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced"),
                                                method="sigmoid", cv=3))]
    elif name == "logreg":
        steps = [("clf", LogisticRegression(C=5.0, max_iter=2000, class_weight="balanced"))]
    elif name == "naive_bayes":
        steps = [("clf", MultinomialNB(alpha=0.1))]
    elif name == "random_forest":
        steps = [("clf", RandomForestClassifier(n_estimators=300, max_features="sqrt",
                                                class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=seed))]
    elif name == "hist_gb":
        steps = [("svd", AdaptiveSVD(n_components=200, random_state=seed)),
                 ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                        early_stopping=True, n_iter_no_change=10,
                                                        class_weight="balanced", random_state=seed))]
    else:
        raise ValueError(f"알 수 없는 모델: {name} (가능: {', '.join(MODEL_NAMES)})")
    return Pipeline([("features", make_features(columns, **feature_kwargs))] + steps)
