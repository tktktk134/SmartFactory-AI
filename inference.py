from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from preprocessing import load_data, preprocess_data
from features import build_features


# 프로젝트 경로 설정
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATHS = {
    "V3.2": BASE_DIR / "models/smartfactory_v3.joblib",
    "V4.4": BASE_DIR / "models/smartfactory_v4.joblib"
}


# 저장된 AI 모델 불러오기
def load_model(version="V3.2"):

    if version not in MODEL_PATHS:
        raise ValueError("지원하지 않는 AI 모델 버전입니다.")

    model_path = MODEL_PATHS[version]

    if not model_path.exists():
        raise FileNotFoundError(
            f"AI 모델 파일 없음: {model_path}"
        )

    bundle = joblib.load(model_path)

    return bundle


# AI 추론 엔진
def run_inference(dataset, bundle):

    sensor_columns = bundle["sensor_columns"]

    # 1. 데이터 자동 전처리
    clean_data, summary = preprocess_data(
        dataset,
        sensor_columns
    )

    # 모델 입력에 필요한 원본 데이터만 선택
    input_columns = [
        "Num", "Timestamp", "cycle"
    ] + list(sensor_columns)

    clean_data = clean_data[input_columns].copy()

    # 2. 학습 변수 자동 생성
    feature_data = build_features(
        clean_data,
        sensor_columns
    )

    # 분석 결과 저장
    result = clean_data.loc[
        feature_data.index
    ].copy()

    # 3. 이상 유형별 AI 분석
    for target, members in bundle["models"].items():

        model_scores = []

        for model, columns in members:

            # 필수 학습 변수 검사
            missing = [
                col for col in columns
                if col not in feature_data.columns
            ]

            if missing:
                raise ValueError(
                    f"학습 변수 누락: {missing}"
                )

            X = feature_data[columns]

            # 결측값 및 무한값 확인
            if not np.isfinite(X.to_numpy()).all():
                raise ValueError(
                    "학습 변수에 비정상 값이 존재합니다."
                )

            # 이상 클래스의 예측 점수 확인
            positive_index = list(
                model.classes_
            ).index(1)

            score = model.predict_proba(
                X
            )[:, positive_index]

            if not np.isfinite(score).all():
                raise ValueError("AI 예측 점수 오류")

            model_scores.append(score)

        # 4. 개별 또는 앙상블 AI 점수 계산
        probability = np.mean(
            model_scores,
            axis=0
        )

        # 5. 저장된 판단 기준 적용
        threshold = bundle["thresholds"][target]

        prediction = (
            probability >= threshold
        ).astype(int)

        # 6. AI 분석 결과 기록
        result[f"{target}_score"] = probability

        result[f"{target}_prediction"] = prediction

        result[f"{target}_status"] = np.where(
            prediction == 1,
            "Anomaly",
            "Normal"
        )

    # 7. 종합 이상 판단
    prediction_columns = [
        f"{target}_prediction"
        for target in bundle["models"]
    ]

    result["Overall_Anomaly"] = (
        result[prediction_columns]
        .any(axis=1)
        .astype(int)
    )

    result["Overall_Status"] = np.where(
        result["Overall_Anomaly"] == 1,
        "Anomaly",
        "Normal"
    )

    # 8. 종합 분석 정보
    summary["model_version"] = bundle["version"]

    summary["anomaly_count"] = int(
        result["Overall_Anomaly"].sum()
    )

    summary["normal_count"] = (
        len(result) - summary["anomaly_count"]
    )

    summary["anomaly_rate"] = (
        summary["anomaly_count"] / len(result) * 100
    )

    return result, summary


# 파일 입력부터 AI 분석까지 자동 실행
def analyze_file(file, version="V3.2"):

    bundle = load_model(version)

    dataset = load_data(file)

    return run_inference(
        dataset,
        bundle
    )


# 독립적인 AI 추론 엔진 테스트
if __name__ == "__main__":

    print("\n=== SmartFactory-AI 추론 엔진 검증 ===")

    raw_data = load_data(
        BASE_DIR / "data/dataset_02052023.xlsx"
    )

    # 정답 없이도 분석 가능한지 검증
    raw_data = raw_data.drop(
        columns=[
            "Robot_ProtectiveStop",
            "grip_lost"
        ],
        errors="ignore"
    )

    test_results = {}

    for version in ["V3.2", "V4.4"]:

        print(f"\n=== {version} AI 분석 ===")

        bundle = load_model(version)

        result, summary = run_inference(
            raw_data,
            bundle
        )

        test_results[version] = result

        print("AI 모델:", summary["model_version"])
        print("원본 데이터:", summary["original_count"])
        print("분석 데이터:", summary["clean_count"])
        print("정상 판단:", summary["normal_count"])
        print("이상 판단:", summary["anomaly_count"])

        print(
            "이상 판단 비율:",
            round(summary["anomaly_rate"], 2),
            "%"
        )

        print("\n=== 이상 유형별 분석 결과 ===")

        for target in bundle["models"]:

            count = result[
                f"{target}_prediction"
            ].sum()

            print("\n분석 대상:", target)
            print("이상 판단 기록:", count)
            print(
                "판단 기준:",
                bundle["thresholds"][target]
            )

        print("\n=== AI 분석 결과 미리보기 ===")

        preview_columns = [
            "Num",
            "cycle",
            "Robot_ProtectiveStop_score",
            "grip_lost_score",
            "Overall_Status"
        ]

        print(
            result[preview_columns]
            .head(10)
            .round(4)
            .to_string(index=False)
        )

        assert len(result) == summary["clean_count"]

        print(f"\n{version} AI 추론 성공")

    # 동일한 보호 정지 모델의 결과 일치 확인
    stop_column = "Robot_ProtectiveStop_score"

    identical = np.allclose(
        test_results["V3.2"][stop_column],
        test_results["V4.4"][stop_column],
        rtol=0,
        atol=1e-12
    )

    print("\n보호 정지 모델 결과 일치:", identical)

    assert identical

    print("\nSmartFactory-AI 추론 엔진 검증 완료")
    