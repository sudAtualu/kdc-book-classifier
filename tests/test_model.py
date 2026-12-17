import numpy as np
import pandas as pd
import pytest

from kdc_classifier import KDCClassifier
from kdc_classifier.data import deduplicate, prepare_training_data, preprocess
from kdc_classifier.dummy import make_dummy_books
from kdc_classifier.evaluate import align_proba, cross_validate, simulate_thresholds
from kdc_classifier.model import build_model


@pytest.fixture(scope="module")
def data():
    df = preprocess(make_dummy_books(n_books=800, seed=0), verbose=False)
    return prepare_training_data(deduplicate(df, verbose=False), max_rows=None, verbose=False)


@pytest.fixture(scope="module")
def clf(data):
    return KDCClassifier.fit(data, "linear_svm")


def test_build_model_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_model("transformer")


@pytest.mark.parametrize("name", ["linear_svm", "logreg", "naive_bayes"])
def test_models_learn_dummy_data(data, name):
    oof, folds, classes = cross_validate(data, name, n_splits=3, verbose=False)
    assert oof.shape == (len(data), len(classes))
    np.testing.assert_allclose(oof.sum(1), 1.0, atol=1e-6)
    # 더미 데이터는 분야 단어가 제목에 들어 있으므로 우연(10%)보다 훨씬 잘 맞아야 한다
    assert folds["accuracy"].mean() > 0.6


def test_predict_returns_top2_and_decision(clf):
    p = clf.predict("파이썬 프로그래밍 입문", threshold=0.0)
    assert p.top1 != p.top2
    assert p.top1_prob >= p.top2_prob
    assert p.auto is True and p.decision == "자동 분류"
    assert sum(p.probabilities.values()) == pytest.approx(1.0, abs=1e-3)

    strict = clf.predict("파이썬 프로그래밍 입문", threshold=1.01)
    assert strict.auto is False and "사서 검토" in strict.decision


def test_predict_obvious_title(clf):
    assert clf.predict("조선 왕조 역사").top1 in (9, 3)       # 역사 또는 경계 분류(사회과학)
    assert clf.predict("수학 물리학").top1 in (4, 5)


def test_predict_rejects_empty_title(clf):
    with pytest.raises(ValueError):
        clf.predict("   ")


def test_predict_many(clf):
    books = pd.DataFrame({"title": ["소설 편지", "영어 문법"], "author": ["", None], "publisher": ["", ""]})
    out = clf.predict_many(books)
    assert list(out.columns) == ["title", "top1_name", "top1_prob", "top2_name", "top2_prob", "decision"]
    assert len(out) == 2


def test_save_and_load_roundtrip(clf, tmp_path):
    path = tmp_path / "model.joblib"
    clf.save(str(path))
    loaded = KDCClassifier.load(str(path))
    assert loaded.metadata["model"] == "linear_svm"
    a, b = clf.predict("불교 신앙"), loaded.predict("불교 신앙")
    assert a.probabilities == b.probabilities


def test_load_plain_pipeline(clf, tmp_path):
    # 노트북이 저장한 '파이프라인만 있는' 파일도 읽을 수 있어야 한다
    import joblib
    path = tmp_path / "plain.joblib"
    joblib.dump(clf.pipeline, path)
    assert KDCClassifier.load(str(path)).predict("미술 사진").top1_name


def test_align_proba_reorders_columns():
    proba = np.array([[0.2, 0.8]])
    out = align_proba(proba, model_classes=[9, 3], classes=[3, 8, 9])
    np.testing.assert_allclose(out, [[0.8, 0.0, 0.2]])


def test_simulate_thresholds_counts():
    classes = np.array([0, 1])
    y = np.array([0, 1, 1, 0])
    proba = np.array([[0.9, 0.1],    # 자동, 정답
                      [0.95, 0.05],  # 자동, 오답
                      [0.4, 0.6],    # 검토
                      [0.3, 0.7]])   # 검토
    sim = simulate_thresholds(y, proba, classes, thresholds=[0.8]).iloc[0]
    assert sim["auto_share"] == 0.5
    assert sim["auto_accuracy"] == 0.5
    assert sim["auto_errors"] == 1
    assert sim["review_count"] == 2
    assert sim["review_top2_hit"] == 1.0    # 2개 클래스면 Top-2는 항상 적중
