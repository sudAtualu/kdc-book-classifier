"""KDC 대분류 추천 데모 (Gradio).

로컬 실행:
    pip install -e ".[demo]"
    python demo/app.py            # demo/kdc_model.joblib 이 필요 (README 참고)

Hugging Face Spaces 에서는 이 파일이 app.py 로 바로 실행된다.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# 저장소 안에서 실행할 때는 src/ 의 패키지를, Space 에서는 같은 폴더의 패키지를 쓴다
for candidate in (HERE, HERE.parent / "src"):
    if (candidate / "kdc_classifier").is_dir() and str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from kdc_classifier import KDCClassifier  # noqa: E402

MODEL_PATH = os.environ.get("KDC_MODEL_PATH", str(HERE / "kdc_model.joblib"))
clf = KDCClassifier.load(MODEL_PATH)

EXAMPLES = [
    ["채식주의자", "한강 지음", "창비", 0.80],
    ["혼자 공부하는 파이썬", "윤인성 지음", "한빛미디어", 0.80],
    ["한국 정치의 역사적 기원", "", "", 0.80],
    ["코스모스", "칼 세이건 지음", "사이언스북스", 0.80],
    ["미술관에 간 화학자", "", "", 0.80],
]

INTRO = """
# 📚 KDC 대분류 자동 추천

책의 **제목·저자·출판사**만 보고 한국십진분류(KDC) 대분류를 추천합니다.
확신도가 기준값 이상이면 **자동 분류**, 아니면 **1·2위 후보를 붙여 사서 검토**로 넘깁니다.

- 모델: 글자 n-gram TF-IDF + 선형 SVM (확률 보정)
- 학습 데이터: 서울 동작구 구립도서관 11곳 소장 목록 187,206종 (공공데이터포털, 2026-02-24)
- 5-fold 교차검증: 정확도 0.739 · Macro-F1 0.645 · **Top-2 정확도 0.872**
- 기준값 80%일 때 전체의 약 29%를 정확도 95.7%로 자동 처리 (도서관끼리의 분류 일치율 94.1%)
"""

FOOTNOTE = """
**참고** · 제목만으로 주제를 알기 어려운 책(문학과 경계에 있는 책, 총류·철학)에서 약합니다.
실제 분류를 대체하는 도구가 아니라 사서의 판단을 돕는 추천 도구입니다.
"""


def classify(title: str, author: str, publisher: str, threshold: float):
    if not title or not title.strip():
        raise gr.Error("제목을 입력하세요.")
    p = clf.predict(title, author or "", publisher or "", threshold=threshold)
    if p.auto:
        verdict = (f"### ✅ 자동 분류: **{p.top1_name}**\n"
                   f"확신도 {p.top1_prob:.0%} ≥ 기준값 {threshold:.0%}")
    else:
        verdict = (f"### 🔎 사서 검토 필요\n"
                   f"확신도 {p.top1_prob:.0%} < 기준값 {threshold:.0%} → "
                   f"후보 **{p.top1_name}** ({p.top1_prob:.0%}) / **{p.top2_name}** ({p.top2_prob:.0%})")
    return verdict, p.probabilities


def classify_file(file, threshold: float):
    """CSV(열: title, author, publisher 또는 도서명/저자/출판사)를 한 번에 분류"""
    if file is None:
        raise gr.Error("CSV 파일을 올려 주세요.")
    path = file if isinstance(file, str) else file.name
    df = None
    for enc in ("utf-8-sig", "cp949"):
        try:
            df = pd.read_csv(path, dtype=str, encoding=enc).fillna("")
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise gr.Error("CSV 인코딩을 읽을 수 없습니다 (UTF-8 또는 CP949).")
    df = df.rename(columns={"도서명": "title", "서명": "title", "저자": "author", "출판사": "publisher"})
    if "title" not in df.columns:
        raise gr.Error("'title' 또는 '도서명' 열이 필요합니다.")
    for col in ("author", "publisher"):
        if col not in df.columns:
            df[col] = ""
    df = df[df["title"].str.strip() != ""].head(1000)
    out = clf.predict_many(df[["title", "author", "publisher"]], threshold=threshold)
    out.columns = ["제목", "1위", "1위 확률", "2위", "2위 확률", "판정"]
    n_auto = int((out["판정"] == "자동 분류").sum())
    summary = f"**{len(out):,}권** 중 자동 분류 **{n_auto:,}권 ({n_auto / max(len(out), 1):.0%})**, 사서 검토 {len(out) - n_auto:,}권"
    return summary, out


with gr.Blocks(title="KDC 대분류 자동 추천") as demo:
    gr.Markdown(INTRO)
    with gr.Tab("한 권 분류"):
        with gr.Row():
            with gr.Column():
                title = gr.Textbox(label="제목", placeholder="예: 채식주의자")
                author = gr.Textbox(label="저자 (선택)", placeholder="예: 한강 지음")
                publisher = gr.Textbox(label="출판사 (선택)", placeholder="예: 창비")
                threshold = gr.Slider(0.5, 0.95, value=0.80, step=0.05, label="자동 분류 기준값 (확신도)")
                btn = gr.Button("분류하기", variant="primary")
            with gr.Column():
                verdict = gr.Markdown()
                probs = gr.Label(label="분류별 확률", num_top_classes=5)
        gr.Examples(EXAMPLES, inputs=[title, author, publisher, threshold])
        btn.click(classify, [title, author, publisher, threshold], [verdict, probs])
        title.submit(classify, [title, author, publisher, threshold], [verdict, probs])
    with gr.Tab("여러 권 (CSV)"):
        gr.Markdown("`title`(또는 `도서명`) 열이 있는 CSV를 올리면 최대 1,000권까지 한 번에 분류합니다. "
                    "`author`·`publisher` 열은 있으면 사용합니다.")
        with gr.Row():
            file = gr.File(label="CSV 파일", file_types=[".csv"])
            threshold_b = gr.Slider(0.5, 0.95, value=0.80, step=0.05, label="자동 분류 기준값 (확신도)")
        btn_b = gr.Button("일괄 분류", variant="primary")
        summary = gr.Markdown()
        table = gr.Dataframe(wrap=True)
        btn_b.click(classify_file, [file, threshold_b], [summary, table])
    gr.Markdown(FOOTNOTE)


if __name__ == "__main__":
    demo.launch()
