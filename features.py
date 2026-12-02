import pandas as pd
import numpy as np


# 센서 데이터 특성 공학 엔진
def build_features(dataset, sensor_columns):

    result = dataset.copy()
    result = result.sort_values("Timestamp")

    # 연속 측정 구간 확인
    time_gap = (
        result["Timestamp"]
        .diff()
        .dt.total_seconds()
    )

    segment = (
        result["cycle"].ne(result["cycle"].shift())
        | time_gap.gt(3)
        | time_gap.le(0)
        | result["Num"].diff().ne(1)
    ).cumsum()

    sensors = result[sensor_columns]
    grouped = sensors.groupby(segment)

    # 직전 측정값 대비 변화량
    delta = grouped.diff().fillna(0)
    delta = delta.add_suffix("_delta")

    # 최근 5개 측정값 평균
    mean5 = grouped.transform(
        lambda x: x.rolling(
            window=5, min_periods=1
        ).mean()
    ).add_suffix("_mean5")

    # 최근 5개 측정값 표준편차
    std5 = grouped.transform(
        lambda x: x.rolling(
            window=5, min_periods=1
        ).std()
    ).fillna(0).add_suffix("_std5")

    result = pd.concat(
        [result, delta, mean5, std5],
        axis=1
    )

    # 관절 전류 및 속도
    current_cols = [
        f"Current_J{i}" for i in range(6)
    ]

    speed_cols = [
        f"Speed_J{i}" for i in range(6)
    ]

    currents = result[current_cols].abs()
    speeds = result[speed_cols].abs()

    total_current = currents.sum(axis=1)
    total_speed = speeds.sum(axis=1)

    total_current = total_current.replace(0, np.nan)
    total_speed = total_speed.replace(0, np.nan)

    # 센서 간 상호관계
    for i in range(6):

        current = currents[f"Current_J{i}"]
        speed = speeds[f"Speed_J{i}"]

        result[f"J{i}_current_speed"] = (
            current * speed
        )

        result[f"J{i}_current_share"] = (
            current / total_current
        ).fillna(0)

        result[f"J{i}_speed_share"] = (
            speed / total_speed
        ).fillna(0)

    result["Joint_current_mean"] = currents.mean(axis=1)
    result["Joint_current_std"] = currents.std(axis=1)

    result["Joint_speed_mean"] = speeds.mean(axis=1)
    result["Joint_speed_std"] = speeds.std(axis=1)

    # 전류 및 속도 중심 시계열 분석
    motion_columns = [
        col for col in sensor_columns
        if col.startswith(("Current_", "Speed_"))
        or col == "Tool_current"
    ]

    motion_grouped = (
        result[motion_columns].groupby(segment)
    )

    # 최근 15개 측정값 평균
    mean15 = motion_grouped.transform(
        lambda x: x.rolling(
            window=15, min_periods=1
        ).mean()
    ).add_suffix("_mean15")

    # 최근 15개 측정값 표준편차
    std15 = motion_grouped.transform(
        lambda x: x.rolling(
            window=15, min_periods=1
        ).std()
    ).fillna(0).add_suffix("_std15")

    result = pd.concat(
        [result, mean15, std15],
        axis=1
    )

    return result
