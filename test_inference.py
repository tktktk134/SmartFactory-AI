import numpy as np
import pandas as pd

from sklearn.metrics import confusion_matrix

from preprocessing import load_data, preprocess_data

from inference import (
    BASE_DIR,
    load_model,
    run_inference
)


print("\n=== SmartFactory-AI 통합 테스트 ===")

raw_data = load_data(
    BASE_DIR / "data/dataset_02052023.xlsx"
)

results = {}


# 1. 모델별 추론 및 데이터 검증
for version in ["V3.2", "V4.4"]:

    bundle = load_model(version)

    result, summary = run_inference(
        raw_data, bundle
    )

    results[version] = result

    assert len(result) == 7355

    assert (
        summary["normal_count"]
        + summary["anomaly_count"]
        == len(result)
    )

    assert result["Num"].is_unique

    for target in bundle["models"]:

        scores = result[f"{target}_score"]

        assert np.isfinite(scores).all()
        assert scores.between(0, 1).all()

        expected = (
            scores >= bundle["thresholds"][target]
        ).astype(int)

        assert np.array_equal(
            expected,
            result[f"{target}_prediction"]
        )

    print(version, "추론 및 데이터 검증: PASS")


# 2. 보호 정지 모델 일치 검증
assert np.allclose(
    results["V3.2"]["Robot_ProtectiveStop_score"],
    results["V4.4"]["Robot_ProtectiveStop_score"],
    rtol=0,
    atol=1e-12
)

print("보호 정지 모델 일치 검증: PASS")


# 3. 기존 독립 평가 결과 재현
bundle = load_model("V3.2")

clean_data, _ = preprocess_data(
    raw_data,
    bundle["sensor_columns"]
)

ordered_test_cycles = (
    clean_data.groupby("cycle")["Timestamp"]
    .min()
    .sort_values()
    .index.tolist()
)

# 기존 최종 평가에 사용한 마지막 48개 사이클
test_cycles = ordered_test_cycles[-48:]

test_data = clean_data[
    clean_data["cycle"].isin(test_cycles)
].copy()

assert len(test_data) == 1887

test_result, _ = run_inference(
    test_data, bundle
)

saved_report = pd.read_csv(
    BASE_DIR / "reports/original_test_results.csv"
)

print("\n=== 기존 독립 평가 결과 재현 ===")

for target in bundle["models"]:

    actual = (
        test_data.set_index("Num")
        .loc[test_result["Num"], target]
        .astype(int)
    )

    predicted = test_result[
        f"{target}_prediction"
    ]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[0, 1]
    ).ravel()

    saved = saved_report[
        saved_report["Target"] == target
    ].iloc[0]

    assert [tn, fp, fn, tp] == [
        int(saved["TN"]),
        int(saved["FP"]),
        int(saved["FN"]),
        int(saved["TP"])
    ], f"{target} 기존 평가 결과 불일치"

    print("\n분석 대상:", target)
    print("정상 탐지:", tn)
    print("이상 탐지:", tp)
    print("오경보:", fp)
    print("미탐지:", fn)
    print("기존 평가 결과 재현: PASS")


# 4. 정답 없는 데이터 분석 검증
unlabeled_data = raw_data.copy()

unlabeled_data.columns = (
    unlabeled_data.columns.astype(str).str.strip()
)

unlabeled_data = unlabeled_data.drop(
    columns=["Robot_ProtectiveStop", "grip_lost"],
    errors="ignore"
)

unlabeled_result, _ = run_inference(
    unlabeled_data,
    bundle
)

pd.testing.assert_frame_equal(
    results["V3.2"],
    unlabeled_result
)

print("\n정답 없는 데이터 추론: PASS")


# 5. 필수 센서 누락 오류 처리 검증
invalid_data = unlabeled_data.drop(
    columns=[bundle["sensor_columns"][0]]
)

try:

    run_inference(invalid_data, bundle)

except ValueError:

    print("필수 센서 누락 오류 처리: PASS")

else:

    raise AssertionError("센서 누락 감지 실패")


print("\n=== 모든 자동 통합 테스트 통과 ===")
