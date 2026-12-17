"""명령줄 학습 스크립트.

예)
    # 교차검증으로 성능을 확인하고, 같은 데이터로 최종 모델을 저장
    python -m kdc_classifier.train --data data/ --cv --out outputs/

    # 전체 데이터(샘플링 없이)로 최종 모델만 학습
    python -m kdc_classifier.train --data data/ --max-rows 0 --out outputs/
"""

from __future__ import annotations

import argparse
import json
import os
import time

from .data import deduplicate, library_agreement, load_library_files, prepare_training_data, preprocess
from .evaluate import calibration_table, cross_validate, simulate_thresholds
from .model import MODEL_NAMES
from .predict import KDCClassifier


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="KDC 대분류 추천 모델 학습")
    p.add_argument("--data", required=True, help="도서관 목록 CSV/엑셀 파일, 폴더 또는 glob 패턴")
    p.add_argument("--model", default="linear_svm", choices=MODEL_NAMES)
    p.add_argument("--max-rows", type=int, default=50_000, help="층화 샘플 크기 (0이면 전체)")
    p.add_argument("--cv", action="store_true", help="5-fold 교차검증과 임계값 시뮬레이션 실행")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="outputs")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    os.makedirs(args.out, exist_ok=True)

    raw = load_library_files(args.data)
    if raw.empty:
        raise SystemExit(f"읽을 수 있는 도서 목록이 없습니다: {args.data}")
    df = preprocess(raw)
    agreement = library_agreement(df)
    if agreement:
        print(f"도서관 간 분류 일치율: {agreement['pair_agreement']:.1%} ({agreement['n_books']:,}종 기준)")
    data = prepare_training_data(deduplicate(df), max_rows=args.max_rows or None, seed=args.seed)
    print(f"학습 데이터: {len(data):,}종")

    report = {"model": args.model, "n_train": len(data),
              "human_agreement": agreement["pair_agreement"] if agreement else None}

    if args.cv:
        print(f"\n[{args.model}] {args.folds}-fold 교차검증")
        oof, folds, classes = cross_validate(data, args.model, n_splits=args.folds, seed=args.seed)
        mean, std = folds[["accuracy", "macro_f1", "top2"]].mean(), folds[["accuracy", "macro_f1", "top2"]].std()
        for k in mean.index:
            print(f"  {k:9s} {mean[k]:.3f} ± {std[k]:.3f}")
        sim = simulate_thresholds(data["kdc"].to_numpy(), oof, classes)
        print("\n임계값 시뮬레이션")
        print(sim.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
        sim.to_csv(os.path.join(args.out, "threshold_simulation.csv"), index=False)
        calibration_table(data["kdc"], oof, classes).to_csv(os.path.join(args.out, "calibration.csv"))
        report["cv"] = {k: {"mean": float(mean[k]), "std": float(std[k])} for k in mean.index}

    t0 = time.time()
    clf = KDCClassifier.fit(data, args.model, seed=args.seed, metadata={"cv": report.get("cv")})
    path = os.path.join(args.out, "kdc_model.joblib")
    clf.save(path)
    print(f"\n최종 모델 저장: {path} ({time.time() - t0:.0f}초)")
    with open(os.path.join(args.out, "train_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
