import pandas as pd
import numpy as np
from pathlib import Path


# 데이터 파일 불러오기
def load_data(file):

    filename = getattr(file, "name", str(file))
    extension = Path(filename).suffix.lower()

    if extension == ".xlsx":
        return pd.read_excel(file)

    elif extension == ".csv":
        return pd.read_csv(file)

    else:
        raise ValueError("Excel 또는 CSV 파일만 지원합니다.")


# 센서 데이터 자동 전처리
def preprocess_data(dataset, sensor_columns):

    result = dataset.copy()
    original_count = len(result)

    # 컬럼 이름 공백 제거
    result.columns = result.columns.astype(str).str.strip()

    # 필수 데이터 항목 확인
    required_columns = [
        "Num", "Timestamp", "cycle"
    ] + list(sensor_columns)

    if result.columns.duplicated().any():
        raise ValueError("중복된 데이터 항목이 존재합니다.")

    missing_columns = [
        col for col in required_columns
        if col not in result.columns
    ]

    if missing_columns:
        raise ValueError(
            f"필수 데이터 항목 누락: {missing_columns}"
        )

    # 시간 데이터 정제
    result["Timestamp"] = (
        result["Timestamp"]
        .astype(str)
        .str.strip()
        .str.strip("\"'")
        .str.strip()
    )

    result["Timestamp"] = pd.to_datetime(
        result["Timestamp"],
        format="mixed",
        utc=True,
        errors="coerce"
    )

    # 센서 및 작업 번호 숫자 형식 변환
    numeric_columns = (
        ["Num", "cycle"] + list(sensor_columns)
    )

    for col in numeric_columns:

        result[col] = pd.to_numeric(
            result[col],
            errors="coerce"
        )

    # 무한값 처리
    result[numeric_columns] = (
        result[numeric_columns]
        .replace([np.inf, -np.inf], np.nan)
    )

    # 필수 센서 데이터 결측값 제거
    result = result.dropna(
        subset=required_columns
    )

    # 시간 순서 정렬
    result = result.sort_values(
        "Timestamp"
    ).reset_index(drop=True)

    if result.empty:
        raise ValueError("분석 가능한 데이터가 없습니다.")

    # 전처리 결과 기록
    summary = {
        "original_count": original_count,
        "clean_count": len(result),
        "removed_count": original_count - len(result),
        "sensor_count": len(sensor_columns),
        "cycle_count": result["cycle"].nunique()
    }

    return result, summary


# 독립적인 전처리 모듈 작동 테스트
if __name__ == "__main__":

    import joblib

    bundle = joblib.load(
        "models/smartfactory_v4.joblib"
    )

    sensor_columns = bundle["sensor_columns"]

    raw_data = load_data(
        "data/dataset_02052023.xlsx"
    )

    clean_data, summary = preprocess_data(
        raw_data,
        sensor_columns
    )

    print("\n=== 데이터 전처리 모듈 검증 ===")

    print("원본 데이터:", summary["original_count"])
    print("정제 데이터:", summary["clean_count"])
    print("제거 데이터:", summary["removed_count"])
    print("센서 변수:", summary["sensor_count"])
    print("작업 사이클:", summary["cycle_count"])

    print("\n=== 데이터 정상 여부 검증 ===")

    print(
        "센서 결측값:",
        clean_data[sensor_columns]
        .isnull().sum().sum()
    )

    print(
        "센서 무한값:",
        np.isinf(clean_data[sensor_columns])
        .sum().sum()
    )

    print(
        "시간 순서 정상:",
        clean_data["Timestamp"]
        .is_monotonic_increasing
    )

    print("\n데이터 전처리 모듈 검증 완료")
    