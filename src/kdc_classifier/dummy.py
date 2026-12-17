"""실행 확인·테스트용 가짜 도서 목록 생성기. (결과 수치는 의미 없음)"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import STD_COLS

_VOCAB = {
    0: ["컴퓨터", "파이썬", "프로그래밍", "데이터", "인공지능", "백과사전", "코딩", "알고리즘"],
    1: ["철학", "심리학", "윤리", "마음", "생각", "논리", "니체", "명상"],
    2: ["불교", "기독교", "성경", "신앙", "기도", "사찰", "선교", "영성"],
    3: ["경제", "정치", "법률", "교육", "사회", "투자", "부동산", "행정"],
    4: ["수학", "물리학", "생물", "화학", "우주", "진화", "자연", "유전자"],
    5: ["의학", "요리", "건강", "공학", "레시피", "다이어트", "자동차", "건축"],
    6: ["미술", "음악", "사진", "디자인", "축구", "영화", "그림", "피아노"],
    7: ["영어", "문법", "단어", "회화", "일본어", "중국어", "토익", "국어"],
    8: ["소설", "시집", "에세이", "달빛", "편지", "기억", "바다", "그림자"],
    9: ["역사", "조선", "고려", "전쟁", "여행", "세계사", "왕조", "독립운동"],
}
_CONFUSABLE = {3: 9, 9: 3, 4: 5, 5: 4, 1: 2, 2: 1, 8: 9, 0: 5, 6: 8, 7: 8}
_WEIGHTS = np.array([7, 6, 4, 15, 6, 12, 8, 4, 30, 8], dtype=float)


def make_dummy_books(n_books: int = 3000, n_libraries: int = 3, seed: int = 42) -> pd.DataFrame:
    """도서관 여러 곳의 소장 목록처럼 생긴 가짜 데이터 (청구기호·ISBN·불일치 포함)"""
    rng = np.random.default_rng(seed)
    generic = ["이야기", "입문", "첫걸음", "완벽 가이드", "우리", "시간", "세상"]
    jamo = list("ㄱㄴㄷㄹㅁㅂㅅㅇㅈㅊㅋㅌㅍㅎ")
    prefixes = ["", "", "", "", "아 ", "R ", "J "]
    rows = []
    for _ in range(n_books):
        label = int(rng.choice(10, p=_WEIGHTS / _WEIGHTS.sum()))
        words = list(rng.choice(_VOCAB[label], rng.integers(1, 3), replace=False))
        if rng.random() < 0.25:
            words.append(rng.choice(_VOCAB[_CONFUSABLE[label]]))
        if rng.random() < 0.6:
            words.append(rng.choice(generic))
        rng.shuffle(words)
        isbn = f"979-11-{rng.integers(1000, 9999)}-{rng.integers(100, 999)}-{rng.integers(0, 9)}"
        for lib in rng.choice(n_libraries, rng.integers(1, n_libraries + 1), replace=False):
            lab = _CONFUSABLE[label] if rng.random() < 0.05 else label
            call_no = (f"{rng.choice(prefixes)}{lab}{rng.integers(0, 100):02d}.{rng.integers(1, 10)}"
                       f"-{rng.choice(jamo)}{rng.integers(10, 99)}{rng.choice(jamo)}")
            rows.append({"title": " ".join(words), "author": "홍길동 지음", "publisher": f"출판사{label}",
                         "isbn": isbn, "call_no": call_no, "library": f"더미도서관{lib + 1}"})
    return pd.DataFrame(rows, columns=STD_COLS)
