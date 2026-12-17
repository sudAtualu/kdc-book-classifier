import numpy as np
import pandas as pd
import pytest

from kdc_classifier.data import (clean_author, clean_text, deduplicate, extract_kdc_main, library_agreement,
                                 map_columns, normalize_isbn, prepare_training_data, preprocess)


@pytest.mark.parametrize("call_no, expected", [
    ("청 911.075-최16ㅂ", 9),      # 별치기호 + 소수점
    ("아 813.8-김24ㅁ", 8),
    ("331.233-루68ㅅ", 3),
    ("R 030-백12ㄱ", 0),            # 0으로 시작하는 분류
    ("J 410.9-기57ㅂ v.2", 4),     # 권차 표기
])
def test_extract_kdc_main(call_no, expected):
    assert extract_kdc_main(call_no) == expected


@pytest.mark.parametrize("call_no", ["별치", "", None, np.nan, "2024-12", "1234.5"])
def test_extract_kdc_main_invalid(call_no):
    # 숫자 세 자리가 단독으로 없으면 라벨을 만들지 않는다 (네 자리 숫자도 제외)
    assert np.isnan(extract_kdc_main(call_no))


def test_clean_text():
    assert clean_text("<b>혼자 공부하는</b> 파이썬!!  (개정판)") == "혼자 공부하는 파이썬 개정판"
    assert clean_text(None) == ""
    assert clean_text("Deep LEARNING") == "deep learning"


def test_clean_author_removes_roles():
    assert clean_author("한강 지음") == "한강"
    assert clean_author("유발 하라리 지음 ; 조현욱 옮김") == "유발 하라리 조현욱"
    assert clean_author("홍길동엮음") == "홍길동"


@pytest.mark.parametrize("raw, expected", [
    ("979-11-6224-383-1", "9791162243831"),
    ("ISBN 978-89-01-12345-6 (세트)", "9788901123456"),
    ("89-01-12345-X", "890112345X"),
    ("123", np.nan),
])
def test_normalize_isbn(raw, expected):
    out = normalize_isbn(raw)
    if isinstance(expected, float):
        assert np.isnan(out)
    else:
        assert out == expected


def test_map_columns_handles_spacing_and_case():
    df = pd.DataFrame(columns=["도서명", "저자", "출판사", "ISBN", "청구 기호", "관리구분"])
    mapping = map_columns(df)
    assert mapping == {"도서명": "title", "저자": "author", "출판사": "publisher",
                       "ISBN": "isbn", "청구 기호": "call_no", "관리구분": "library"}


def _raw():
    return pd.DataFrame([
        {"title": "파이썬 입문", "author": "김 지음", "publisher": "A", "isbn": "9791111111111", "call_no": "005.1-김", "library": "L1"},
        {"title": "파이썬 입문", "author": "김 지음", "publisher": "A", "isbn": "9791111111111", "call_no": "005.1-김", "library": "L2"},
        {"title": "파이썬 입문", "author": "김 지음", "publisher": "A", "isbn": "9791111111111", "call_no": "500.1-김", "library": "L3"},
        {"title": "조선의 역사", "author": "이", "publisher": "B", "isbn": "9792222222222", "call_no": "911-이", "library": "L1"},
        {"title": "조선의 역사", "author": "이", "publisher": "B", "isbn": "9792222222222", "call_no": "911-이", "library": "L2"},
        {"title": "영화 DVD", "author": "", "publisher": "C", "isbn": None, "call_no": "DV 688-영", "library": "L1"},
        {"title": "", "author": "", "publisher": "", "isbn": None, "call_no": "813-가", "library": "L1"},
        {"title": "라벨 없는 책", "author": "", "publisher": "", "isbn": None, "call_no": "별치", "library": "L1"},
    ])


def test_preprocess_drops_dvd_empty_title_and_missing_label():
    df = preprocess(_raw(), verbose=False)
    assert len(df) == 5
    assert set(df["kdc"]) == {0, 5, 9}
    assert df["author"].iloc[0] == "김"


def test_deduplicate_uses_majority_label():
    data = deduplicate(preprocess(_raw(), verbose=False), verbose=False)
    assert len(data) == 2
    labels = dict(zip(data["title"], data["kdc"]))
    assert labels["파이썬 입문"] == 0      # 3곳 중 2곳이 0
    assert labels["조선의 역사"] == 9


def test_library_agreement_pairwise():
    res = library_agreement(preprocess(_raw(), verbose=False))
    # 파이썬 입문: 3쌍 중 1쌍 일치, 조선의 역사: 1쌍 중 1쌍 → 2/4
    assert res["n_books"] == 2
    assert res["pair_agreement"] == pytest.approx(0.5)
    assert res["top_disagreements"] == [((0, 5), 1)]


def test_prepare_training_data_stratified_sampling_keeps_ratio():
    df = pd.DataFrame({"title": [f"t{i}" for i in range(1000)], "author": "", "publisher": "",
                       "kdc": [8] * 700 + [3] * 300})
    out = prepare_training_data(df, max_rows=100, verbose=False)
    assert len(out) == 100
    assert out["kdc"].value_counts().to_dict() == {8: 70, 3: 30}


def test_prepare_training_data_drops_rare_classes():
    df = pd.DataFrame({"title": ["a"] * 30 + ["b"] * 5, "author": "", "publisher": "", "kdc": [1] * 30 + [2] * 5})
    out = prepare_training_data(df, min_class_count=20, max_rows=None, verbose=False)
    assert set(out["kdc"]) == {1}
