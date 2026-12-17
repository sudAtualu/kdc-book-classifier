"""데이터 로드와 전처리.

공공데이터포털 도서관 소장 목록(CSV/엑셀)을 표준 컬럼으로 맞추고,
청구기호에서 KDC 대분류 라벨을 뽑고, 텍스트를 정리하고, ISBN 기준으로 중복을 없앤다.
"""

from __future__ import annotations

import glob
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

STD_COLS = ["title", "author", "publisher", "isbn", "call_no", "library"]

COLUMN_CANDIDATES = {
    "title":     ["도서명", "서명", "표제", "자료명", "책제목", "도서 제목", "TITLE", "BOOK_NM", "title_info"],
    "author":    ["저자", "저자명", "저작자", "지은이", "AUTHOR", "AUTHR_NM", "author_info"],
    "publisher": ["출판사", "발행자", "발행처", "출판사명", "PUBLISHER", "PBLICTE_NM", "pub_info"],
    "isbn":      ["ISBN", "ISBN 값", "ISBN13", "국제표준도서번호", "국제표준도서번호(ISBN)", "ISBN_THIRTEEN_NO"],
    "call_no":   ["청구기호", "청구 기호", "CALL_NO", "KDC분류기호", "분류기호"],
    # 한 파일에 여러 도서관이 들어 있는 경우 (예: 동작구 파일의 '관리구분'에 도서관명이 들어 있음)
    "library":   ["도서관명", "소장도서관", "소장 도서관명", "관리구분"],
}

CALLNO_PATTERN = re.compile(r"(?<!\d)(\d{3})(?!\d)")
ROLE_WORDS = {"지음", "지은이", "저", "글", "그림", "글그림", "옮김", "옮긴이", "역",
              "엮음", "편", "편저", "감수", "외"}
ROLE_SUFFIX = re.compile(r"(지음|옮김|엮음|편저|감수)$")


# ---------------------------------------------------------------- 파일 읽기
def _norm_col(name) -> str:
    """공백·밑줄·괄호·대소문자 차이를 무시하고 비교하기 위한 정규화"""
    return re.sub(r"[\s_()\[\]]+", "", str(name)).lower()


def map_columns(df: pd.DataFrame) -> dict:
    """원본 컬럼명 → 표준 컬럼명 매핑"""
    normalized = {_norm_col(c): c for c in df.columns}
    mapping = {}
    for std, candidates in COLUMN_CANDIDATES.items():
        for cand in candidates:
            original = normalized.get(_norm_col(cand))
            if original is not None and original not in mapping:
                mapping[original] = std
                break
    return mapping


def read_table(path: str) -> pd.DataFrame:
    """CSV(UTF-8/CP949 자동 판별) 또는 엑셀 파일을 문자열로 읽는다."""
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, dtype=str)
    last_err = None
    for enc in ("utf-8-sig", "cp949", "euc-kr"):
        try:
            return pd.read_csv(path, dtype=str, encoding=enc, on_bad_lines="skip")
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"인코딩 판별 실패: {path} ({last_err})")


def load_library_files(pattern: str, verbose: bool = True) -> pd.DataFrame:
    """패턴에 맞는 도서관 목록 파일을 모두 읽어 표준 컬럼(STD_COLS)으로 합친다.

    pattern이 폴더면 그 안의 .csv/.xlsx/.xls를 모두 읽는다.
    """
    if os.path.isdir(pattern):
        pattern = os.path.join(pattern, "*")
    paths = [p for p in sorted(glob.glob(pattern)) if p.lower().endswith((".csv", ".xlsx", ".xls"))]
    frames = []
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        try:
            raw = read_table(path)
        except Exception as e:  # 한 파일이 깨져도 나머지는 읽는다
            if verbose:
                print(f"[건너뜀] {name}: 읽기 실패 - {e}")
            continue
        mapping = map_columns(raw)
        missing = [c for c in ("title", "call_no") if c not in mapping.values()]
        if missing:
            if verbose:
                print(f"[건너뜀] {name}: 필수 컬럼 {missing} 없음. 실제 컬럼: {list(raw.columns)[:15]}")
            continue
        df = raw[list(mapping)].rename(columns=mapping)
        for col in ("author", "publisher", "isbn"):
            if col not in df.columns:
                df[col] = np.nan
        if "library" in df.columns:
            df["library"] = name + "/" + df["library"].fillna("미상").astype(str)
        else:
            df["library"] = name
        frames.append(df[STD_COLS])
        if verbose:
            print(f"[로드] {name}: {len(df):,}행")
    if not frames:
        return pd.DataFrame(columns=STD_COLS)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------- 정리 함수
def extract_kdc_main(call_no) -> float:
    """청구기호에서 첫 세 자리 숫자의 맨 앞자리를 KDC 대분류로 반환한다.

    '청 911.075-최16ㅂ' → 9, '아 813.8-김24ㅁ' → 8, 숫자가 없으면 NaN
    """
    if call_no is None or (isinstance(call_no, float) and np.isnan(call_no)):
        return np.nan
    m = CALLNO_PATTERN.search(str(call_no))
    return int(m.group(1)[0]) if m else np.nan


def clean_text(text) -> str:
    """HTML 태그·특수문자 제거, 공백 정리, 소문자화"""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"[^0-9A-Za-z가-힣ㄱ-ㅎ\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def clean_author(text) -> str:
    """저자 문자열에서 '지음', '옮김' 같은 역할어를 뺀다."""
    tokens = []
    for tok in clean_text(text).split():
        if tok in ROLE_WORDS:
            continue
        tok = ROLE_SUFFIX.sub("", tok) if len(tok) > 3 else tok
        if tok:
            tokens.append(tok)
    return " ".join(tokens)


def normalize_isbn(value):
    """ISBN-13(978/979)을 우선 찾고, 없으면 앞 10자리를 쓴다. 판별 불가면 NaN."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    digits = re.sub(r"[^0-9Xx]", "", str(value)).upper()
    m = re.search(r"97[89]\d{10}", digits)
    if m:
        return m.group(0)
    return digits[:10] if len(digits) >= 10 else np.nan


def clean_inputs(title, author="", publisher="") -> dict:
    """예측 입력 한 건을 학습 때와 같은 방식으로 정리한다."""
    return {"title": clean_text(title), "author": clean_author(author), "publisher": clean_text(publisher)}


# ---------------------------------------------------------------- 전처리 단계
def preprocess(raw: pd.DataFrame, exclude_callno_prefixes=("DV",), verbose: bool = True) -> pd.DataFrame:
    """라벨 추출 + 텍스트 정리. 라벨이나 제목이 없는 행은 뺀다."""
    df = raw.copy()
    if exclude_callno_prefixes:
        prefix = df["call_no"].fillna("").str.extract(r"^\s*([A-Za-z가-힣]+)\s", expand=False)
        drop = prefix.isin(list(exclude_callno_prefixes))
        if verbose:
            print(f"비도서 등 제외(별치기호 {list(exclude_callno_prefixes)}): {int(drop.sum()):,}행")
        df = df[~drop].copy()

    df["kdc"] = df["call_no"].map(extract_kdc_main)
    df["title"] = df["title"].map(clean_text)
    df["author"] = df["author"].map(clean_author)
    df["publisher"] = df["publisher"].map(clean_text)
    df["isbn"] = df["isbn"].map(normalize_isbn)

    n_raw = len(df)
    keep = df["kdc"].notna() & (df["title"] != "")
    df = df[keep].copy()
    df["kdc"] = df["kdc"].astype(int)
    if verbose:
        print(f"라벨·제목 정리: {n_raw:,}행 → {len(df):,}행")
    return df.reset_index(drop=True)


def library_agreement(df: pd.DataFrame) -> dict | None:
    """같은 ISBN을 가진 두 도서관이 같은 대분류를 붙인 비율(쌍 단위 일치율).

    사람 판단의 일관성으로, 모델 성능을 해석하는 기준선으로 쓴다.
    2곳 이상 소장된 책이 없으면 None.
    """
    sub = df.dropna(subset=["isbn"]).drop_duplicates(["isbn", "library"])
    per_isbn = sub.groupby("isbn").agg(n_lib=("library", "nunique"), n_label=("kdc", "nunique"))
    multi = per_isbn[per_isbn["n_lib"] >= 2]
    if multi.empty:
        return None
    sub = sub[sub["isbn"].isin(multi.index)]
    label_counts = sub.groupby(["isbn", "kdc"]).size()
    same_pairs = (label_counts * (label_counts - 1) / 2).groupby(level=0).sum()
    n = multi["n_lib"]
    pair_agree = float(same_pairs.sum() / (n * (n - 1) / 2).sum())

    disagree = Counter()
    for _, labels in sub[sub["isbn"].isin(multi.index[multi["n_label"] > 1])].groupby("isbn")["kdc"]:
        uniq = sorted(set(labels))
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                disagree[(uniq[i], uniq[j])] += 1
    return {"n_books": int(len(multi)), "pair_agreement": pair_agree,
            "full_agreement": float((multi["n_label"] == 1).mean()),
            "top_disagreements": disagree.most_common(5)}


def deduplicate(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """ISBN(없으면 제목+저자) 기준으로 한 권만 남기고, 라벨은 도서관 간 최빈값을 쓴다."""
    df = df.copy()
    df["dedup_key"] = np.where(df["isbn"].notna(), "I:" + df["isbn"].astype(str),
                               "T:" + df["title"] + "|" + df["author"])
    votes = df.groupby(["dedup_key", "kdc"]).size().reset_index(name="votes")
    votes = votes.sort_values(["dedup_key", "votes", "kdc"], ascending=[True, False, True])
    majority = votes.drop_duplicates("dedup_key").set_index("dedup_key")["kdc"]

    data = df.drop_duplicates("dedup_key").set_index("dedup_key")
    data["kdc"] = majority
    data = data.reset_index()
    if verbose:
        print(f"중복 제거: {len(df):,}행 → {len(data):,}종")
    return data


def prepare_training_data(df: pd.DataFrame, min_class_count: int = 20, max_rows: int | None = 50_000,
                          seed: int = 42, verbose: bool = True) -> pd.DataFrame:
    """희귀 분류 제외 + (선택) 층화 샘플링. 반환값은 title/author/publisher/kdc 를 가진다."""
    data = df.copy()
    counts = data["kdc"].value_counts()
    rare = counts[counts < min_class_count].index.tolist()
    if rare:
        if verbose:
            print(f"{min_class_count}건 미만이라 제외한 분류: {rare}")
        data = data[~data["kdc"].isin(rare)]
    if max_rows and len(data) > max_rows:
        frac = max_rows / len(data)
        data = data.groupby("kdc", group_keys=False).sample(frac=frac, random_state=seed)
        if verbose:
            print(f"층화 샘플링: {len(data):,}종")
    data = data.reset_index(drop=True)
    for col in ("title", "author", "publisher"):
        data[col] = data[col].fillna("")
    return data
