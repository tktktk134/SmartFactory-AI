import pandas as pd

# 1. 로봇 센서 데이터 불러오기
df = pd.read_excel("data/dataset_02052023.xlsx")
df.columns = df.columns.str.strip()
# 2. 전체 데이터 크기 확인
print("=== 데이터 크기 ===")
print(df.shape)

# 3. 데이터 항목 확인
print("\n=== 데이터 항목 ===")
print(df.columns.tolist())

# 4. 실제 데이터 확인
print("\n=== 데이터 미리보기 ===")
print(df.head())

# 5. 누락된 데이터 확인
print("\n=== 결측값 확인 ===")
print(df.isnull().sum())

# 6. 데이터 통계 분석
print("\n=== 기초 통계 ===")
print(df.describe())
# 7. 전체 결측 행 확인
print("\n=== 결측값이 포함된 행의 수 ===")
print(df.isnull().any(axis=1).sum())

# 8. 보호 정지 발생 현황
print("\n=== 보호 정지 발생 현황 ===")
print(df["Robot_ProtectiveStop"].value_counts(dropna=False))

# 9. 제품 파지 실패 현황
print("\n=== 제품 파지 실패 현황 ===")
print(df["grip_lost"].value_counts(dropna=False))

# 10. 작업 사이클 분석
print("\n=== 작업 사이클 종류 수 ===")
print(df["cycle"].nunique())

print("\n=== 작업 사이클별 데이터 수 ===")
print(df["cycle"].value_counts().head(20))

# 11. 데이터 측정 순서 확인
print("\n=== 시간 및 작업 사이클 ===")
print(df[["Num", "Timestamp", "cycle"]].head(20))
# 12. 데이터 전처리
print("\n=== 데이터 전처리 ===")

clean_df = df.dropna().copy()

# 원본 시간 데이터 보존
raw_timestamp = clean_df["Timestamp"].copy()

# 공백 및 따옴표 제거
timestamp_text = (
    raw_timestamp
    .astype(str)
    .str.strip(" \t\r\n\"'")
)

# 시간 데이터 변환
clean_df["Timestamp"] = pd.to_datetime(
    timestamp_text,
    format="ISO8601",
    utc=True,
    errors="coerce"
)

# 시간 변환 결과 검증
invalid_mask = clean_df["Timestamp"].isna()
invalid_count = invalid_mask.sum()

print("시간 변환 실패 데이터:", invalid_count)

if invalid_count > 0:
    print("\n=== 정제 후에도 실패한 데이터 ===")
    print(timestamp_text[invalid_mask].map(repr).head(30))
    raise ValueError("시간 데이터 추가 정제 필요")

# 시간 순서대로 데이터 정렬
clean_df = clean_df.sort_values(
    "Timestamp"
).reset_index(drop=True)

print("전처리 이전 데이터:", len(df))
print("전처리 이후 데이터:", len(clean_df))

# 13. AI 학습용 센서 변수 선정
sensor_columns = [
    col for col in clean_df.columns
    if col.startswith(
        ("Current_", "Temperature_", "Speed_")
    ) or col == "Tool_current"
]

print("\n=== AI 학습용 센서 ===")
print(sensor_columns)
print("전체 센서 변수 수:", len(sensor_columns))

# 14. 작업 사이클별 이상 상태 확인
cycle_summary = clean_df.groupby("cycle").agg(
    samples=("Num", "count"),
    protective_stop=("Robot_ProtectiveStop", "max"),
    grip_loss=("grip_lost", "max")
)

print("\n=== 작업 사이클 분석 ===")
print(cycle_summary.head(20))

print("\n=== 이상 기록이 있는 사이클 수 ===")
print(cycle_summary[["protective_stop", "grip_loss"]].sum())
# 15. 학습, 검증, 평가 데이터 분리
print("\n=== AI 학습 데이터 분리 ===")

# 작업 사이클을 최초 측정 시간 순으로 정렬
cycle_order = (
    clean_df.groupby("cycle")["Timestamp"]
    .min()
    .sort_values()
    .index
)

# 데이터 분리 기준 설정
n_cycles = len(cycle_order)

train_end = int(n_cycles * 0.6)
val_end = int(n_cycles * 0.8)

# 작업 사이클 분리
train_cycles = cycle_order[:train_end]
val_cycles = cycle_order[train_end:val_end]
test_cycles = cycle_order[val_end:]

# 각 사이클에 해당하는 데이터 추출
train_df = clean_df[
    clean_df["cycle"].isin(train_cycles)
].copy()

val_df = clean_df[
    clean_df["cycle"].isin(val_cycles)
].copy()

test_df = clean_df[
    clean_df["cycle"].isin(test_cycles)
].copy()

# 분리 결과 확인
for name, dataset in [
    ("학습", train_df),
    ("검증", val_df),
    ("평가", test_df)
]:
    print(f"\n=== {name} 데이터 ===")
    print("작업 사이클 수:", dataset["cycle"].nunique())
    print("센서 데이터 수:", len(dataset))
    print("보호 정지 기록:", dataset["Robot_ProtectiveStop"].sum())
    print("파지 실패 기록:", dataset["grip_lost"].sum())

# 사이클 중복 확인
assert not set(train_cycles) & set(val_cycles)
assert not set(train_cycles) & set(test_cycles)
assert not set(val_cycles) & set(test_cycles)

# 시간 순서 중복 확인
print("\n=== 시간 순서 검증 ===")

print(
    "학습-검증 시간 분리:",
    train_df["Timestamp"].max() < val_df["Timestamp"].min()
)

print(
    "검증-평가 시간 분리:",
    val_df["Timestamp"].max() < test_df["Timestamp"].min()
)

print("\n작업 사이클 중복 없음")
# 16. Isolation Forest 모델 개발
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

print("\n=== Isolation Forest 모델 학습 ===")

# 보호 정지와 파지 실패가 없는 학습 사이클 선정
train_status = train_df.groupby("cycle")[
    ["Robot_ProtectiveStop", "grip_lost"]
].max()

normal_cycles = train_status.index[
    (train_status["Robot_ProtectiveStop"] == 0)
    & (train_status["grip_lost"] == False)
]

# 정상 사이클의 센서 데이터 추출
normal_train = train_df[
    train_df["cycle"].isin(normal_cycles)
]

X_train = normal_train[sensor_columns]
X_val = val_df[sensor_columns]

print("정상 학습 사이클:", len(normal_cycles))
print("정상 학습 데이터:", len(X_train))
print("학습 센서 변수:", len(sensor_columns))

# AI 모델 생성
isolation_model = IsolationForest(
    n_estimators=200,
    contamination=0.05,
    random_state=42,
    n_jobs=-1
)

# AI 모델 학습
isolation_model.fit(X_train)

print("AI 모델 학습 완료")

# 17. 검증 데이터 이상 탐지
val_prediction = isolation_model.predict(X_val)

# 예측 결과 변환: 정상 0, 이상 1
val_prediction = (val_prediction == -1).astype(int)

# 이상 점수 계산
val_anomaly_score = -isolation_model.score_samples(X_val)

# 실제 보호 정지 또는 파지 실패 기록
y_val = (
    (val_df["Robot_ProtectiveStop"] == 1)
    | (val_df["grip_lost"] == True)
).astype(int)

# 18. AI 모델 성능 검증
print("\n=== Isolation Forest 검증 결과 ===")

print("전체 검증 데이터:", len(X_val))
print("실제 이상 기록:", y_val.sum())
print("AI 이상 탐지:", val_prediction.sum())

print("\n=== 성능 평가 ===")
print(classification_report(
    y_val,
    val_prediction,
    labels=[0, 1],
    target_names=["Normal", "Anomaly"],
    zero_division=0
))

print("\n=== 혼동 행렬 ===")
print(confusion_matrix(
    y_val,
    val_prediction,
    labels=[0, 1]
))

print("\n=== 이상 점수 범위 ===")
print("최소:", val_anomaly_score.min())
print("최대:", val_anomaly_score.max())
# 19. Random Forest 모델 개발
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score

print("\n=== Random Forest 모델 학습 ===")

# 학습 및 검증용 센서 데이터
X_rf_train = train_df[sensor_columns]
X_rf_val = val_df[sensor_columns]

# 이상 상태별 모델 저장
rf_models = {}

# 보호 정지 및 파지 실패 개별 학습
for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} 모델 ===")

    y_rf_train = train_df[target].astype(int)
    y_rf_val = val_df[target].astype(int)

    # 모델 생성
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    # AI 모델 학습
    model.fit(X_rf_train, y_rf_train)

    # 학습 모델 보관
    rf_models[target] = model

    # 검증 데이터 예측
    prediction = model.predict(X_rf_val)
    probability = model.predict_proba(X_rf_val)[:, 1]

    # 성능 평가
    print(classification_report(
        y_rf_val,
        prediction,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0
    ))

    print("혼동 행렬:")
    print(confusion_matrix(
        y_rf_val,
        prediction,
        labels=[0, 1]
    ))

    print("Average Precision:",
          average_precision_score(
              y_rf_val, probability
          ))

    # 센서별 중요도 분석
    importance = pd.Series(
        model.feature_importances_,
        index=sensor_columns
    ).sort_values(ascending=False)

    print("\n=== 주요 센서 중요도 TOP 10 ===")
    print(importance.head(10))
# 20. Random Forest 판단 기준 최적화
import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import f1_score

print("\n=== AI 판단 기준 최적화 ===")

optimal_thresholds = {}

for target, model in rf_models.items():

    print(f"\n=== {target} 기준 최적화 ===")

    y_true = val_df[target].astype(int)

    probability = model.predict_proba(
        X_rf_val
    )[:, 1]

    # 판단 기준별 정밀도와 재현율 계산
    precision, recall, thresholds = (
        precision_recall_curve(
            y_true, probability
        )
    )

    # 판단 기준별 F1 Score 계산
    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    # 가장 높은 F1 Score의 판단 기준 선정
    best_index = np.argmax(f1_scores)
    best_threshold = thresholds[best_index]

    optimal_thresholds[target] = best_threshold

    # 최적화된 기준으로 이상 판단
    optimized_prediction = (
        probability >= best_threshold
    ).astype(int)

    baseline_prediction = model.predict(X_rf_val)

    print("기존 판단 기준: 0.5")
    print("최적 판단 기준:", best_threshold)

    print("기존 F1 Score:",
          f1_score(y_true, baseline_prediction))

    print("개선 F1 Score:",
          f1_score(y_true, optimized_prediction))

    print("\n=== 최적화 이후 성능 ===")

    print(classification_report(
        y_true,
        optimized_prediction,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0
    ))

    print("혼동 행렬:")
    print(confusion_matrix(
        y_true,
        optimized_prediction,
        labels=[0, 1]
    ))# 21. 시계열 특성 공학
print("\n=== 시계열 특성 공학 ===")

def create_time_features(dataset):

    result = dataset.copy()

    # 시간 순서대로 데이터 정렬
    result = result.sort_values("Timestamp")

    # 측정 시간 간격 확인
    time_gap = result["Timestamp"].diff().dt.total_seconds()

    # 작업 사이클 변경 및 데이터 단절 구분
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
    rolling_mean = grouped.transform(
        lambda x: x.rolling(
            window=5, min_periods=1
        ).mean()
    )
    rolling_mean = rolling_mean.add_suffix("_mean5")

    # 최근 5개 측정값 표준편차
    rolling_std = grouped.transform(
        lambda x: x.rolling(
            window=5, min_periods=1
        ).std()
    ).fillna(0)
    rolling_std = rolling_std.add_suffix("_std5")

    # 기존 데이터와 새로운 특성 결합
    result = pd.concat(
        [result, delta, rolling_mean, rolling_std],
        axis=1
    )

    # 이전 측정값 활용 가능 여부 확인
    print("연속 측정 데이터 수:",
          int((segment == segment.shift()).sum()))

    return result


# 학습 및 검증 데이터 특성 확장
train_feature_df = create_time_features(train_df)
val_feature_df = create_time_features(val_df)

# 전체 학습 변수 구성
feature_columns = sensor_columns.copy()

for suffix in ["_delta", "_mean5", "_std5"]:
    feature_columns.extend(
        [col + suffix for col in sensor_columns]
    )

print("기존 학습 변수:", len(sensor_columns))
print("개선 학습 변수:", len(feature_columns))

# 데이터 정상 여부 검증
print("\n=== 특성 공학 결과 검증 ===")

for name, dataset in [
    ("학습", train_feature_df),
    ("검증", val_feature_df)
]:
    print(f"\n{name} 데이터")
    print("데이터 수:", len(dataset))
    print("결측값:",
          dataset[feature_columns].isnull().sum().sum())
    print("무한값:",
          np.isinf(dataset[feature_columns]).sum().sum())
    # 22. 시계열 기반 개선 AI 모델 V2.0
from sklearn.metrics import (
    precision_score,
    recall_score,
    roc_auc_score
)

print("\n=== 개선 AI 모델 V2.0 학습 ===")

# 76개 학습 변수 적용
X_v2_train = train_feature_df[feature_columns]
X_v2_val = val_feature_df[feature_columns]

v2_models = {}
v2_thresholds = {}
comparison_results = []

for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} 개선 모델 ===")

    y_train = train_feature_df[target].astype(int)
    y_val = val_feature_df[target].astype(int)

    # 기존 모델과 동일한 학습 조건
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    # 개선 모델 학습
    model.fit(X_v2_train, y_train)
    v2_models[target] = model

    # 개선 모델 예측 점수
    probability = model.predict_proba(X_v2_val)[:, 1]

    # 최적 판단 기준 탐색
    precision, recall, thresholds = (
        precision_recall_curve(y_val, probability)
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_scores)
    best_threshold = thresholds[best_index]

    v2_thresholds[target] = best_threshold

    prediction = (
        probability >= best_threshold
    ).astype(int)

    # 기존 모델 예측 결과
    old_model = rf_models[target]

    old_probability = old_model.predict_proba(
        val_feature_df[sensor_columns]
    )[:, 1]

    old_prediction = (
        old_probability >= optimal_thresholds[target]
    ).astype(int)

    # 기존 모델과 개선 모델 성능 비교
    for version, prob, pred in [
        ("V1.1", old_probability, old_prediction),
        ("V2.0", probability, prediction)
    ]:

        tn, fp, fn, tp = confusion_matrix(
            y_val, pred, labels=[0, 1]
        ).ravel()

        comparison_results.append({
            "Target": target,
            "Version": version,
            "AP": average_precision_score(y_val, prob),
            "ROC-AUC": roc_auc_score(y_val, prob),
            "F1": f1_score(y_val, pred),
            "Precision": precision_score(
                y_val, pred, zero_division=0
            ),
            "Recall": recall_score(
                y_val, pred, zero_division=0
            ),
            "FPR": fp / (fp + tn),
            "TP": tp,
            "FP": fp,
            "FN": fn
        })

    print("최적 판단 기준:", best_threshold)

    print("\n=== 개선 모델 성능 ===")
    print(classification_report(
        y_val,
        prediction,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0
    ))

    # 개선 모델 변수 중요도
    importance = pd.Series(
        model.feature_importances_,
        index=feature_columns
    ).sort_values(ascending=False)

    print("\n=== 주요 학습 변수 TOP 10 ===")
    print(importance.head(10))


# 23. 모델 개선 결과 종합 비교
comparison_df = pd.DataFrame(comparison_results)

print("\n=== V1.1 vs V2.0 성능 비교 ===")
print(comparison_df.round(4).to_string(index=False))
# 24. 센서 간 상호관계 특성 공학
print("\n=== 센서 간 상호관계 분석 ===")

def create_interaction_features(dataset):

    result = dataset.copy()

    current_cols = [
        f"Current_J{i}" for i in range(6)
    ]

    speed_cols = [
        f"Speed_J{i}" for i in range(6)
    ]

    # 관절별 전류 및 속도의 절댓값
    currents = result[current_cols].abs()
    speeds = result[speed_cols].abs()

    # 전체 관절 전류 및 속도 합계
    total_current = currents.sum(axis=1)
    total_speed = speeds.sum(axis=1)

    # 0으로 나누는 오류 방지
    total_current = total_current.replace(0, np.nan)
    total_speed = total_speed.replace(0, np.nan)

    # 관절별 상호작용 변수 생성
    for i in range(6):

        current = currents[f"Current_J{i}"]
        speed = speeds[f"Speed_J{i}"]

        # 전류와 속도의 상호작용
        result[f"J{i}_current_speed"] = (
            current * speed
        )

        # 전체 관절 대비 전류 비중
        result[f"J{i}_current_share"] = (
            current / total_current
        ).fillna(0)

        # 전체 관절 대비 속도 비중
        result[f"J{i}_speed_share"] = (
            speed / total_speed
        ).fillna(0)

    # 전체 관절의 작동 특성
    result["Joint_current_mean"] = currents.mean(axis=1)
    result["Joint_current_std"] = currents.std(axis=1)

    result["Joint_speed_mean"] = speeds.mean(axis=1)
    result["Joint_speed_std"] = speeds.std(axis=1)

    return result


# 기존 시계열 데이터에 상호관계 변수 추가
train_interaction_df = create_interaction_features(
    train_feature_df
)

val_interaction_df = create_interaction_features(
    val_feature_df
)

# 새롭게 추가된 변수 확인
interaction_columns = [
    col for col in train_interaction_df.columns
    if col not in train_feature_df.columns
]

# 최종 학습 변수 구성
v21_feature_columns = (
    feature_columns + interaction_columns
)

print("기존 학습 변수:", len(feature_columns))
print("추가 학습 변수:", len(interaction_columns))
print("최종 학습 변수:", len(v21_feature_columns))

print("\n=== 추가된 학습 변수 ===")

for col in interaction_columns:
    print(col)

# 데이터 정상 여부 검증
print("\n=== 상호관계 특성 검증 ===")

for name, dataset in [
    ("학습", train_interaction_df),
    ("검증", val_interaction_df)
]:

    print(f"\n{name} 데이터")
    print("데이터 수:", len(dataset))

    print("결측값:",
          dataset[v21_feature_columns]
          .isnull().sum().sum())

    print("무한값:",
          np.isinf(
              dataset[v21_feature_columns]
          ).sum().sum())
    # 25. 상호관계 기반 개선 AI 모델 V2.1
print("\n=== 개선 AI 모델 V2.1 학습 ===")

X_v21_train = train_interaction_df[v21_feature_columns]
X_v21_val = val_interaction_df[v21_feature_columns]

v21_models = {}
v21_thresholds = {}
v21_results = []

for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} V2.1 모델 ===")

    y_train = train_interaction_df[target].astype(int)
    y_val = val_interaction_df[target].astype(int)

    # 기존 모델과 동일한 학습 조건
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    # 98개 변수를 기반으로 AI 학습
    model.fit(X_v21_train, y_train)

    v21_models[target] = model

    # 검증 데이터 예측
    probability = model.predict_proba(
        X_v21_val
    )[:, 1]

    # 판단 기준 최적화
    precision, recall, thresholds = (
        precision_recall_curve(y_val, probability)
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    best_index = np.argmax(f1_scores)
    best_threshold = thresholds[best_index]

    v21_thresholds[target] = best_threshold

    prediction = (
        probability >= best_threshold
    ).astype(int)

    # 혼동 행렬 계산
    tn, fp, fn, tp = confusion_matrix(
        y_val, prediction, labels=[0, 1]
    ).ravel()

    # 성능 평가 결과 저장
    v21_results.append({
        "Target": target,
        "Version": "V2.1",
        "AP": average_precision_score(
            y_val, probability
        ),
        "ROC-AUC": roc_auc_score(
            y_val, probability
        ),
        "F1": f1_score(y_val, prediction),
        "Precision": precision_score(
            y_val, prediction, zero_division=0
        ),
        "Recall": recall_score(
            y_val, prediction, zero_division=0
        ),
        "FPR": fp / (fp + tn),
        "TP": tp,
        "FP": fp,
        "FN": fn
    })

    print("최적 판단 기준:", best_threshold)

    print("\n=== V2.1 모델 성능 ===")

    print(classification_report(
        y_val,
        prediction,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0
    ))

    # 전체 변수 중요도 분석
    importance = pd.Series(
        model.feature_importances_,
        index=v21_feature_columns
    ).sort_values(ascending=False)

    print("\n=== 주요 학습 변수 TOP 10 ===")
    print(importance.head(10))

    # 새롭게 추가한 상호관계 변수 중요도
    print("\n=== 상호관계 변수 중요도 TOP 10 ===")
    print(
        importance.loc[interaction_columns]
        .sort_values(ascending=False)
        .head(10)
    )


# 26. 전체 모델 성능 종합 비교
all_comparison_df = pd.concat(
    [
        comparison_df,
        pd.DataFrame(v21_results)
    ],
    ignore_index=True
)

print("\n=== 전체 모델 성능 종합 비교 ===")

for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} ===")

    result = all_comparison_df[
        all_comparison_df["Target"] == target
    ].drop(columns="Target")

    print(result.round(4).to_string(index=False))
    # 27. 하이퍼파라미터 최적화 V2.2
from sklearn.model_selection import TimeSeriesSplit

print("\n=== 하이퍼파라미터 최적화 ===")

# 기존 학습 변수 구성 비교
feature_sets = {
    "19": (train_df, val_df, sensor_columns),
    "76": (train_feature_df, val_feature_df, feature_columns),
    "98": (
        train_interaction_df,
        val_interaction_df,
        v21_feature_columns
    )
}

# 비교할 모델 학습 설정
parameter_sets = [
    {
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt"
    },
    {
        "max_depth": 10,
        "min_samples_leaf": 2,
        "max_features": "sqrt"
    },
    {
        "max_depth": 16,
        "min_samples_leaf": 3,
        "max_features": 0.5
    }
]

# 작업 사이클을 시간 순서대로 정렬
ordered_cycles = (
    train_df.groupby("cycle")["Timestamp"]
    .min()
    .sort_values()
    .index.to_numpy()
)

# 3회 시계열 교차 검증
tscv = TimeSeriesSplit(n_splits=3)
cv_splits = list(tscv.split(ordered_cycles))

tuned_models = {}
tuned_thresholds = {}
tuned_features = {}
tuned_results = []

for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} 최적화 ===")

    search_results = []

    for feature_name, (train_data, val_data, columns) in feature_sets.items():

        for params in parameter_sets:

            fold_scores = []

            for train_idx, val_idx in cv_splits:

                fold_train = train_data[
                    train_data["cycle"].isin(
                        ordered_cycles[train_idx]
                    )
                ]

                fold_val = train_data[
                    train_data["cycle"].isin(
                        ordered_cycles[val_idx]
                    )
                ]

                y_fold_train = fold_train[target].astype(int)
                y_fold_val = fold_val[target].astype(int)

                # 정상·이상 데이터가 모두 존재하는지 확인
                if (
                    y_fold_train.nunique() < 2
                    or y_fold_val.nunique() < 2
                ):
                    continue

                model = RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                    **params
                )

                model.fit(
                    fold_train[columns],
                    y_fold_train
                )

                probability = model.predict_proba(
                    fold_val[columns]
                )[:, 1]

                score = average_precision_score(
                    y_fold_val,
                    probability
                )

                fold_scores.append(score)

            if len(fold_scores) >= 2:

                mean_ap = np.mean(fold_scores)

                search_results.append({
                    "Features": feature_name,
                    "Parameters": params,
                    "CV_AP": mean_ap,
                    "Folds": len(fold_scores)
                })

                print(
                    "변수:", feature_name,
                    "설정:", params,
                    "CV AP:", round(mean_ap, 4)
                )

    # 교차 검증 성능이 가장 높은 설정 선정
    if not search_results:
        raise ValueError("유효한 교차 검증 결과 없음")

    best = max(
        search_results,
        key=lambda x: x["CV_AP"]
    )

    print("\n=== 최적 학습 설정 ===")
    print(best)

    train_data, val_data, columns = feature_sets[
        best["Features"]
    ]

    # 선정된 설정으로 전체 학습 데이터 재학습
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
        **best["Parameters"]
    )

    model.fit(
        train_data[columns],
        train_data[target].astype(int)
    )

    # 기존 검증 데이터 성능 확인
    y_true = val_data[target].astype(int)

    probability = model.predict_proba(
        val_data[columns]
    )[:, 1]

    precision, recall, thresholds = (
        precision_recall_curve(y_true, probability)
    )

    f1_scores = (
        2 * precision[:-1] * recall[:-1]
        / (precision[:-1] + recall[:-1] + 1e-10)
    )

    threshold = thresholds[np.argmax(f1_scores)]

    prediction = (
        probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, prediction, labels=[0, 1]
    ).ravel()

    # 최적화 모델 저장
    tuned_models[target] = model
    tuned_thresholds[target] = threshold
    tuned_features[target] = columns

    tuned_results.append({
        "Target": target,
        "Version": "V2.2",
        "Features": len(columns),
        "AP": average_precision_score(
            y_true, probability
        ),
        "ROC-AUC": roc_auc_score(
            y_true, probability
        ),
        "F1": f1_score(y_true, prediction),
        "Precision": precision_score(
            y_true, prediction, zero_division=0
        ),
        "Recall": recall_score(
            y_true, prediction, zero_division=0
        ),
        "FPR": fp / (fp + tn),
        "TP": tp,
        "FP": fp,
        "FN": fn
    })

    print("\n=== 최적화 모델 성능 ===")

    print(classification_report(
        y_true,
        prediction,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0
    ))


# 28. 하이퍼파라미터 최적화 결과 비교
tuned_comparison_df = pd.concat(
    [
        all_comparison_df,
        pd.DataFrame(tuned_results)
    ],
    ignore_index=True
)

print("\n=== 전체 AI 모델 최종 비교 ===")

for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} ===")

    result = tuned_comparison_df[
        tuned_comparison_df["Target"] == target
    ].drop(columns="Target")

    print(result.round(4).to_string(index=False))
    # 29. 추가 머신러닝 알고리즘 비교 V3.0
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier
)
from sklearn.base import clone

print("\n=== 추가 AI 알고리즘 비교 ===")

# 비교할 새로운 AI 알고리즘
algorithms = {
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=10,
        class_weight="balanced",
        early_stopping=False,
        random_state=42
    )
}

alternative_models = {}
alternative_thresholds = {}
alternative_features = {}
alternative_results = []

for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} 알고리즘 비교 ===")

    for algorithm_name, estimator in algorithms.items():

        search_results = []

        # 19개, 76개, 98개 변수 비교
        for feature_name, (
            train_data, val_data, columns
        ) in feature_sets.items():

            fold_scores = []

            # 시계열 교차 검증
            for train_idx, val_idx in cv_splits:

                fold_train = train_data[
                    train_data["cycle"].isin(
                        ordered_cycles[train_idx]
                    )
                ]

                fold_val = train_data[
                    train_data["cycle"].isin(
                        ordered_cycles[val_idx]
                    )
                ]

                y_fold_train = fold_train[target].astype(int)
                y_fold_val = fold_val[target].astype(int)

                if (
                    y_fold_train.nunique() < 2
                    or y_fold_val.nunique() < 2
                ):
                    continue

                # 각 실험에 독립적인 모델 생성
                model = clone(estimator)

                model.fit(
                    fold_train[columns],
                    y_fold_train
                )

                probability = model.predict_proba(
                    fold_val[columns]
                )[:, 1]

                fold_scores.append(
                    average_precision_score(
                        y_fold_val, probability
                    )
                )

            if len(fold_scores) >= 2:

                mean_ap = np.mean(fold_scores)

                search_results.append({
                    "Features": feature_name,
                    "CV_AP": mean_ap,
                    "Folds": len(fold_scores)
                })

                print(
                    algorithm_name,
                    "변수:", feature_name,
                    "CV AP:", round(mean_ap, 4)
                )

        if not search_results:
            raise ValueError("유효한 교차 검증 결과 없음")

        # 교차 검증 기준 최적 변수 선정
        best = max(
            search_results,
            key=lambda x: x["CV_AP"]
        )

        print("\n최적 변수 구성:", best)

        train_data, val_data, columns = feature_sets[
            best["Features"]
        ]

        # 전체 학습 데이터로 재학습
        model = clone(estimator)

        model.fit(
            train_data[columns],
            train_data[target].astype(int)
        )

        # 검증 데이터 예측
        y_true = val_data[target].astype(int)

        probability = model.predict_proba(
            val_data[columns]
        )[:, 1]

        # F1 기준 판단 임계값 선정
        precision, recall, thresholds = (
            precision_recall_curve(
                y_true, probability
            )
        )

        f1_scores = (
            2 * precision[:-1] * recall[:-1]
            / (precision[:-1] + recall[:-1] + 1e-10)
        )

        threshold = thresholds[np.argmax(f1_scores)]

        prediction = (
            probability >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, prediction, labels=[0, 1]
        ).ravel()

        # 학습 모델 및 설정 보관
        key = (target, algorithm_name)

        alternative_models[key] = model
        alternative_thresholds[key] = threshold
        alternative_features[key] = columns

        # 성능 평가 결과 저장
        alternative_results.append({
            "Target": target,
            "Version": algorithm_name,
            "Features": len(columns),
            "CV_AP": best["CV_AP"],
            "AP": average_precision_score(
                y_true, probability
            ),
            "ROC-AUC": roc_auc_score(
                y_true, probability
            ),
            "F1": f1_score(y_true, prediction),
            "Precision": precision_score(
                y_true, prediction, zero_division=0
            ),
            "Recall": recall_score(
                y_true, prediction, zero_division=0
            ),
            "FPR": fp / (fp + tn),
            "TP": tp,
            "FP": fp,
            "FN": fn
        })

        print("\n=== 검증 데이터 성능 ===")

        print(classification_report(
            y_true,
            prediction,
            labels=[0, 1],
            target_names=["Normal", "Anomaly"],
            zero_division=0
        ))

        print("판단 기준:", threshold)


# 30. 전체 알고리즘 성능 비교
final_comparison_df = pd.concat(
    [
        tuned_comparison_df,
        pd.DataFrame(alternative_results)
    ],
    ignore_index=True
)

# 이전 모델의 변수 개수 표시
feature_counts = {
    "V1.1": 19,
    "V2.0": 76,
    "V2.1": 98
}

final_comparison_df["Features"] = (
    final_comparison_df["Features"].fillna(
        final_comparison_df["Version"].map(
            feature_counts
        )
    )
)

print("\n=== 전체 알고리즘 성능 비교 ===")

for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} ===")

    result = final_comparison_df[
        final_comparison_df["Target"] == target
    ]

    print(
        result[
            [
                "Version", "Features",
                "AP", "ROC-AUC", "F1",
                "Precision", "Recall", "FPR"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== 세부 탐지 결과 ===")

    print(
        result[
            ["Version", "TP", "FP", "FN"]
        ].to_string(index=False)
    )
    # 31. 앙상블 AI 모델 개발 V3.1
print("\n=== 앙상블 AI 모델 개발 ===")

ensemble_models = {}
ensemble_thresholds = {}
ensemble_results = []

for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} 앙상블 분석 ===")

    # 기존 모델과 학습 변수 구성
    model_pool = {
        "RF_V2.0": (
            v2_models[target],
            feature_columns
        ),
        "RF_V2.1": (
            v21_models[target],
            v21_feature_columns
        ),
        "RF_V2.2": (
            tuned_models[target],
            tuned_features[target]
        ),
        "GB": (
            alternative_models[
                (target, "HistGradientBoosting")
            ],
            alternative_features[
                (target, "HistGradientBoosting")
            ]
        )
    }

    # 실제 이상 기록
    y_true = val_interaction_df[target].astype(int)

    # 각 모델의 예측 점수 계산
    model_scores = {}

    for name, (model, columns) in model_pool.items():

        model_scores[name] = model.predict_proba(
            val_interaction_df[columns]
        )[:, 1]

    # 앙상블 모델 조합
    combinations = {
        "Ensemble_A": [
            "RF_V2.0", "GB"
        ],
        "Ensemble_B": [
            "RF_V2.1", "GB"
        ],
        "Ensemble_C": [
            "RF_V2.2", "GB"
        ],
        "Ensemble_D": [
            "RF_V2.0", "RF_V2.1", "GB"
        ]
    }

    for name, members in combinations.items():

        # 각 AI의 예측 점수를 동일 비중으로 결합
        probability = np.mean(
            [model_scores[m] for m in members],
            axis=0
        )

        # 판단 기준 최적화
        precision, recall, thresholds = (
            precision_recall_curve(
                y_true, probability
            )
        )

        f1_scores = (
            2 * precision[:-1] * recall[:-1]
            / (precision[:-1] + recall[:-1] + 1e-10)
        )

        threshold = thresholds[np.argmax(f1_scores)]

        prediction = (
            probability >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, prediction, labels=[0, 1]
        ).ravel()

        key = (target, name)

        # 앙상블 구성 저장
        ensemble_models[key] = [
            model_pool[m] for m in members
        ]

        ensemble_thresholds[key] = threshold

        # 성능 평가 결과 저장
        ensemble_results.append({
            "Target": target,
            "Version": name,
            "AP": average_precision_score(
                y_true, probability
            ),
            "ROC-AUC": roc_auc_score(
                y_true, probability
            ),
            "F1": f1_score(y_true, prediction),
            "Precision": precision_score(
                y_true, prediction, zero_division=0
            ),
            "Recall": recall_score(
                y_true, prediction, zero_division=0
            ),
            "FPR": fp / (fp + tn),
            "TP": tp,
            "FP": fp,
            "FN": fn
        })

        print("\n모델:", name)
        print("결합 AI:", members)
        print("판단 기준:", threshold)
        print("AP:", average_precision_score(
            y_true, probability
        ))
        print("F1:", f1_score(y_true, prediction))


# 32. 개별 AI 및 앙상블 AI 성능 비교
ensemble_comparison_df = pd.concat(
    [
        final_comparison_df,
        pd.DataFrame(ensemble_results)
    ],
    ignore_index=True
)

print("\n=== 개별 AI vs 앙상블 AI 성능 비교 ===")

for target in ["Robot_ProtectiveStop", "grip_lost"]:

    print(f"\n=== {target} ===")

    result = ensemble_comparison_df[
        ensemble_comparison_df["Target"] == target
    ]

    result = result.sort_values(
        "AP", ascending=False
    )

    print(
        result[
            [
                "Version", "AP", "ROC-AUC",
                "F1", "Precision", "Recall", "FPR"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n=== 세부 탐지 결과 ===")

    print(
        result[
            ["Version", "TP", "FP", "FN"]
        ].to_string(index=False)
    )
    # 33. 최종 AI 모델 선정
print("\n=== 최종 AI 모델 선정 ===")

stop_target = "Robot_ProtectiveStop"
grip_target = "grip_lost"

# 최종 AI 모델 구성
final_members = {
    stop_target: [
        (
            alternative_models[
                (stop_target, "HistGradientBoosting")
            ],
            alternative_features[
                (stop_target, "HistGradientBoosting")
            ]
        )
    ],

    grip_target: ensemble_models[
        (grip_target, "Ensemble_D")
    ]
}

# 검증 단계에서 확정한 판단 기준
final_thresholds = {
    stop_target: alternative_thresholds[
        (stop_target, "HistGradientBoosting")
    ],

    grip_target: ensemble_thresholds[
        (grip_target, "Ensemble_D")
    ]
}

final_versions = {
    stop_target: "HistGradientBoosting",
    grip_target: "Ensemble_D"
}

for target in final_members:

    print("\n분석 대상:", target)
    print("선정 모델:", final_versions[target])
    print("결합 모델 수:", len(final_members[target]))
    print("확정 판단 기준:", final_thresholds[target])


# 34. 독립적인 최종 성능 평가
print("\n=== 독립적인 최종 성능 평가 ===")

# 평가 데이터 특성 공학
test_feature_df = create_time_features(test_df)

test_interaction_df = create_interaction_features(
    test_feature_df
)

# 평가 데이터 검증
assert len(test_interaction_df) == len(test_df)

assert np.isfinite(
    test_interaction_df[v21_feature_columns]
).all().all()

final_test_results = []

for target, members in final_members.items():

    print(f"\n=== {target} 최종 평가 ===")

    y_true = test_interaction_df[target].astype(int)

    # 개별 AI 또는 앙상블 AI 추론
    probability = np.mean(
        [
            model.predict_proba(
                test_interaction_df[columns]
            )[:, 1]

            for model, columns in members
        ],
        axis=0
    )

    # 확정된 판단 기준 적용
    threshold = final_thresholds[target]

    prediction = (
        probability >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true, prediction, labels=[0, 1]
    ).ravel()

    # 최종 성능 저장
    final_test_results.append({
        "Target": target,
        "Model": final_versions[target],
        "AP": average_precision_score(
            y_true, probability
        ),
        "ROC-AUC": roc_auc_score(
            y_true, probability
        ),
        "F1": f1_score(y_true, prediction),
        "Precision": precision_score(
            y_true, prediction, zero_division=0
        ),
        "Recall": recall_score(
            y_true, prediction, zero_division=0
        ),
        "FPR": fp / (fp + tn),
        "Accuracy": (tp + tn) / len(y_true),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn
    })

    print("전체 평가 데이터:", len(y_true))
    print("실제 이상 기록:", y_true.sum())
    print("AI 이상 판단:", prediction.sum())

    print("\n=== 최종 성능 평가 ===")

    print(classification_report(
        y_true,
        prediction,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        zero_division=0
    ))

    print("혼동 행렬:")
    print(confusion_matrix(
        y_true, prediction, labels=[0, 1]
    ))


# 35. 최종 평가 결과 종합
final_test_df = pd.DataFrame(final_test_results)

print("\n=== 최종 AI 성능 종합 결과 ===")

for target in final_members:

    result = final_test_df[
        final_test_df["Target"] == target
    ].iloc[0]

    print(f"\n=== {target} ===")
    print(result.to_string())


# 검증 성능과 최종 평가 성능 비교
print("\n=== 검증 vs 최종 평가 ===")

for target, version in final_versions.items():

    validation_result = ensemble_comparison_df[
        (ensemble_comparison_df["Target"] == target)
        & (ensemble_comparison_df["Version"] == version)
    ].iloc[0]

    test_result = final_test_df[
        final_test_df["Target"] == target
    ].iloc[0]

    print(f"\n=== {target} ===")

    for metric in [
        "AP", "ROC-AUC", "F1",
        "Precision", "Recall", "FPR"
    ]:

        print(
            metric,
            "검증:", round(validation_result[metric], 4),
            "최종:", round(test_result[metric], 4)
        )
        # 36. 파지 실패 AI 성능 하락 원인 분석
print("\n=== 파지 실패 AI 원인 분석 V4.0 ===")

target = "grip_lost"

# 37. 데이터별 파지 실패 분포 분석
for name, dataset in [
    ("학습", train_df),
    ("검증", val_df)
]:

    print(f"\n=== {name} 데이터 분포 ===")

    labels = dataset[target].astype(int)

    print("전체 데이터:", len(dataset))
    print("정상 기록:", (labels == 0).sum())
    print("파지 실패 기록:", labels.sum())
    print("파지 실패 비율:", round(labels.mean() * 100, 2))

    cycle_status = dataset.groupby("cycle")[target].max()

    print("전체 작업 사이클:", len(cycle_status))
    print("파지 실패 사이클:", cycle_status.sum())


# 38. 정상 및 이상 센서 분포 비교
print("\n=== 센서 데이터 분포 변화 분석 ===")

train_normal = train_df[
    train_df[target] == False
]

train_abnormal = train_df[
    train_df[target] == True
]

val_normal = val_df[
    val_df[target] == False
]

val_abnormal = val_df[
    val_df[target] == True
]

distribution_results = []

for col in sensor_columns:

    # 학습용 정상 데이터의 변동 범위
    scale = (
        train_normal[col].quantile(0.75)
        - train_normal[col].quantile(0.25)
    )

    # 변동 범위가 0이면 표준편차 활용
    if scale == 0:
        scale = train_normal[col].std()

    if not np.isfinite(scale) or scale == 0:
        continue

    normal_shift = abs(
        val_normal[col].median()
        - train_normal[col].median()
    ) / scale

    abnormal_shift = abs(
        val_abnormal[col].median()
        - train_abnormal[col].median()
    ) / scale

    distribution_results.append({
        "Sensor": col,
        "Normal_Shift": normal_shift,
        "Anomaly_Shift": abnormal_shift
    })

distribution_df = pd.DataFrame(distribution_results)

print("\n=== 이상 상태 분포 변화 TOP 10 ===")

print(
    distribution_df
    .sort_values("Anomaly_Shift", ascending=False)
    .head(10)
    .round(4)
    .to_string(index=False)
)

print("\n=== 정상 상태 분포 변화 TOP 10 ===")

print(
    distribution_df
    .sort_values("Normal_Shift", ascending=False)
    .head(10)
    .round(4)
    .to_string(index=False)
)


# 39. 작업 시간에 따른 파지 실패 분석
print("\n=== 작업 구간별 파지 실패 분석 ===")

for name, dataset in [
    ("학습", train_df),
    ("검증", val_df)
]:

    analysis = dataset.copy()

    cycle_start = analysis.groupby(
        "cycle"
    )["Timestamp"].transform("min")

    analysis["Elapsed_seconds"] = (
        analysis["Timestamp"] - cycle_start
    ).dt.total_seconds()

    analysis["Time_Section"] = pd.cut(
        analysis["Elapsed_seconds"],
        bins=[0, 5, 10, 15, 20, np.inf],
        labels=[
            "0-5s",
            "5-10s",
            "10-15s",
            "15-20s",
            "20s+"
        ],
        right=False
    )

    section_summary = analysis.groupby(
        "Time_Section",
        observed=True
    ).agg(
        Samples=(target, "count"),
        Grip_Loss=(target, "sum")
    )

    section_summary["Loss_Rate"] = (
        section_summary["Grip_Loss"]
        / section_summary["Samples"]
        * 100
    )

    print(f"\n=== {name} 작업 구간 분석 ===")
    print(section_summary.round(2).to_string())

print("\n파지 실패 원인 기초 분석 완료")
# 40. 파지 실패 전용 특성 공학 V4.1
print("\n=== 파지 실패 전용 특성 공학 ===")

def create_grip_features(dataset):

    result = dataset.copy()
    result = result.sort_values("Timestamp")

    # 온도 센서 선정
    temperature_cols = [
        col for col in sensor_columns
        if col.startswith("Temperature_")
    ]

    # 측정 시간 간격 확인
    time_gap = (
        result["Timestamp"]
        .diff()
        .dt.total_seconds()
    )

    # 연속 측정 구간 구분
    segment = (
        result["cycle"].ne(result["cycle"].shift())
        | time_gap.gt(3)
        | time_gap.le(0)
        | result["Num"].diff().ne(1)
    ).cumsum()

    # 연속 구간의 최초 온도
    initial_temperature = (
        result[temperature_cols]
        .groupby(segment)
        .transform("first")
    )

    # 시작 온도 대비 상대적 변화량
    relative_temperature = (
        result[temperature_cols]
        - initial_temperature
    )

    relative_temperature = (
        relative_temperature.add_suffix("_relative")
    )

    result = pd.concat(
        [result, relative_temperature],
        axis=1
    )

    # 작업 시작 시간 확인
    cycle_start = result.groupby(
        "cycle"
    )["Timestamp"].transform("min")

    # 현재까지 작업 경과 시간
    result["Elapsed_seconds"] = (
        result["Timestamp"] - cycle_start
    ).dt.total_seconds()

    return result


# 학습 및 검증 데이터 변환
train_grip_df = create_grip_features(
    train_interaction_df
)

val_grip_df = create_grip_features(
    val_interaction_df
)


# 41. 파지 실패 학습 변수 후보 구성
temperature_cols = [
    col for col in sensor_columns
    if col.startswith("Temperature_")
]

# 제거할 절대 온도 관련 변수
absolute_temperature_cols = (
    temperature_cols
    + [col + "_mean5" for col in temperature_cols]
)

# A: 절대 온도 및 온도 이동평균 제외
grip_features_a = [
    col for col in v21_feature_columns
    if col not in absolute_temperature_cols
]

# B: 상대적 온도 변화량 추가
grip_features_b = (
    grip_features_a
    + [col + "_relative" for col in temperature_cols]
)

# C: 작업 경과 시간 추가
grip_features_c = (
    grip_features_b
    + ["Elapsed_seconds"]
)

# 비교할 학습 변수 구성
grip_feature_sets = {
    "Baseline": v21_feature_columns,
    "V4.1-A": grip_features_a,
    "V4.1-B": grip_features_b,
    "V4.1-C": grip_features_c
}


# 42. 특성 공학 결과 검증
print("\n=== 파지 실패 학습 변수 비교 ===")

for name, columns in grip_feature_sets.items():

    print(f"\n=== {name} ===")
    print("학습 변수 수:", len(columns))

    for data_name, dataset in [
        ("학습", train_grip_df),
        ("검증", val_grip_df)
    ]:

        print(data_name, "데이터 수:", len(dataset))

        print("결측값:",
              dataset[columns]
              .isnull().sum().sum())

        print("무한값:",
              np.isinf(dataset[columns])
              .sum().sum())

print("\n=== 신규 변수 미리보기 ===")

new_grip_columns = [
    col + "_relative"
    for col in temperature_cols
] + ["Elapsed_seconds"]

print(
    train_grip_df[new_grip_columns]
    .head(10)
    .round(4)
    .to_string(index=False)
)

print("\n파지 실패 전용 특성 공학 완료")
# 43. 파지 실패 전용 변수 성능 검증
print("\n=== 파지 실패 특성 비교 실험 ===")

grip_ablation_results = {}
grip_ablation_models = {}

target = "grip_lost"

for name, columns in grip_feature_sets.items():

    print(f"\n=== {name} 모델 학습 ===")

    fold_scores = []

    # 학습 데이터 내부 시계열 교차 검증
    for fold, (train_idx, val_idx) in enumerate(
        cv_splits, start=1
    ):

        fold_train = train_grip_df[
            train_grip_df["cycle"].isin(
                ordered_cycles[train_idx]
            )
        ]

        fold_val = train_grip_df[
            train_grip_df["cycle"].isin(
                ordered_cycles[val_idx]
            )
        ]

        y_fold_train = fold_train[target].astype(int)
        y_fold_val = fold_val[target].astype(int)

        if (
            y_fold_train.nunique() < 2
            or y_fold_val.nunique() < 2
        ):
            print("교차 검증 제외:", fold)
            continue

        model = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            fold_train[columns],
            y_fold_train
        )

        probability = model.predict_proba(
            fold_val[columns]
        )[:, 1]

        ap = average_precision_score(
            y_fold_val, probability
        )

        fold_scores.append(ap)

        print(f"Fold {fold} AP:", round(ap, 4))

    if len(fold_scores) < 2:
        raise ValueError("교차 검증 데이터 부족")

    # 전체 학습 데이터로 모델 재학습
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        train_grip_df[columns],
        train_grip_df[target].astype(int)
    )

    grip_ablation_models[name] = model

    # 기존 검증 데이터 평가
    y_true = val_grip_df[target].astype(int)

    probability = model.predict_proba(
        val_grip_df[columns]
    )[:, 1]

    grip_ablation_results[name] = {
        "Features": len(columns),
        "CV_AP": np.mean(fold_scores),
        "CV_STD": np.std(fold_scores),
        "CV_Folds": len(fold_scores),
        "Validation_AP": average_precision_score(
            y_true, probability
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probability
        )
    }


# 44. 파지 실패 전용 변수 비교 결과
grip_ablation_df = pd.DataFrame(
    grip_ablation_results
).T

print("\n=== 파지 실패 변수 성능 종합 비교 ===")

print(
    grip_ablation_df
    .sort_values("CV_AP", ascending=False)
    .round(4)
    .to_string()
)
# 45. 다중 시계열 특성 공학 V4.2
print("\n=== 다중 시계열 특성 공학 ===")

def create_multiwindow_features(dataset):

    result = dataset.copy()
    result = result.sort_values("Timestamp")

    time_gap = (
        result["Timestamp"]
        .diff()
        .dt.total_seconds()
    )

    # 연속 측정 구간 분리
    segment = (
        result["cycle"].ne(result["cycle"].shift())
        | time_gap.gt(3)
        | time_gap.le(0)
        | result["Num"].diff().ne(1)
    ).cumsum()

    # 전류 및 속도 중심 변수 선정
    motion_columns = [
        col for col in sensor_columns
        if col.startswith(("Current_", "Speed_"))
        or col == "Tool_current"
    ]

    grouped = result[motion_columns].groupby(segment)

    feature_frames = []
    window_columns = {}

    # 여러 시간 범위에서 작동 패턴 분석
    for window in [3, 10, 15]:

        rolling_mean = grouped.transform(
            lambda x: x.rolling(
                window=window,
                min_periods=1
            ).mean()
        ).add_suffix(f"_mean{window}")

        rolling_std = grouped.transform(
            lambda x: x.rolling(
                window=window,
                min_periods=1
            ).std()
        ).fillna(0).add_suffix(f"_std{window}")

        feature_frames.extend([
            rolling_mean,
            rolling_std
        ])

        window_columns[window] = (
            rolling_mean.columns.tolist()
            + rolling_std.columns.tolist()
        )

    result = pd.concat(
        [result] + feature_frames,
        axis=1
    )

    return result, window_columns


# 학습 및 검증 데이터 변환
train_multi_df, window_columns = (
    create_multiwindow_features(train_grip_df)
)

val_multi_df, _ = (
    create_multiwindow_features(val_grip_df)
)


# 46. 다중 시계열 모델 후보 구성
multi_feature_sets = {
    "Baseline": v21_feature_columns,
    "V4.1-B": grip_features_b
}

for window in [3, 10, 15]:

    multi_feature_sets[f"Baseline_W{window}"] = (
        v21_feature_columns
        + window_columns[window]
    )

    multi_feature_sets[f"Relative_W{window}"] = (
        grip_features_b
        + window_columns[window]
    )


# 47. 다중 시계열 데이터 검증
print("\n=== 다중 시계열 변수 구성 ===")

for name, columns in multi_feature_sets.items():

    print(f"\n=== {name} ===")
    print("학습 변수 수:", len(columns))

    for data_name, dataset in [
        ("학습", train_multi_df),
        ("검증", val_multi_df)
    ]:

        values = dataset[columns]

        print(data_name, "데이터 수:", len(values))
        print("결측값:", values.isnull().sum().sum())
        print("무한값:", np.isinf(values).sum().sum())

        assert np.isfinite(values).all().all()

print("\n다중 시계열 특성 공학 완료")
# 48. 다중 시계열 AI 모델 재학습 V4.2
print("\n=== 다중 시계열 모델 재학습 ===")

target = "grip_lost"

multi_models = {}
multi_results = []
multi_fold_results = []

for name, columns in multi_feature_sets.items():

    print(f"\n=== {name} 모델 학습 ===")

    fold_scores = []

    # 작업 사이클 단위 시계열 교차 검증
    for fold, (train_idx, val_idx) in enumerate(
        cv_splits, start=1
    ):

        fold_train = train_multi_df[
            train_multi_df["cycle"].isin(
                ordered_cycles[train_idx]
            )
        ]

        fold_val = train_multi_df[
            train_multi_df["cycle"].isin(
                ordered_cycles[val_idx]
            )
        ]

        # 시간 순서 검증
        assert (
            fold_train["Timestamp"].max()
            < fold_val["Timestamp"].min()
        )

        y_fold_train = fold_train[target].astype(int)
        y_fold_val = fold_val[target].astype(int)

        if (
            y_fold_train.nunique() < 2
            or y_fold_val.nunique() < 2
        ):
            raise ValueError(
                f"Fold {fold} 정상 또는 이상 데이터 부족"
            )

        # 기존 모델과 동일한 학습 조건
        model = RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        )

        model.fit(
            fold_train[columns],
            y_fold_train
        )

        probability = model.predict_proba(
            fold_val[columns]
        )[:, 1]

        # 교차 검증 성능
        ap = average_precision_score(
            y_fold_val, probability
        )

        prevalence = y_fold_val.mean()

        fold_scores.append(ap)

        multi_fold_results.append({
            "Model": name,
            "Fold": fold,
            "Train_Samples": len(fold_train),
            "Train_Anomaly": y_fold_train.sum(),
            "Val_Samples": len(fold_val),
            "Val_Anomaly": y_fold_val.sum(),
            "Anomaly_Rate": prevalence,
            "AP": ap
        })

        print(
            f"Fold {fold}",
            "AP:", round(ap, 4),
            "이상 비율:", round(prevalence, 4)
        )

    # 전체 학습 데이터로 재학습
    model = RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        train_multi_df[columns],
        train_multi_df[target].astype(int)
    )

    multi_models[name] = model

    # 기존 검증 데이터 성능 확인
    y_true = val_multi_df[target].astype(int)

    probability = model.predict_proba(
        val_multi_df[columns]
    )[:, 1]

    multi_results.append({
        "Model": name,
        "Features": len(columns),
        "CV_AP": np.mean(fold_scores),
        "CV_STD": np.std(fold_scores),
        "Min_AP": np.min(fold_scores),
        "Max_AP": np.max(fold_scores),
        "Validation_AP": average_precision_score(
            y_true, probability
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probability
        )
    })


# 49. 다중 시계열 성능 종합 비교
multi_comparison_df = pd.DataFrame(
    multi_results
)

multi_comparison_df = (
    multi_comparison_df.sort_values(
        "CV_AP", ascending=False
    )
)

print("\n=== 다중 시계열 성능 종합 비교 ===")

print(
    multi_comparison_df
    .round(4)
    .to_string(index=False)
)


# 50. 교차 검증 구간별 성능 분석
multi_fold_df = pd.DataFrame(
    multi_fold_results
)

fold_ap_table = multi_fold_df.pivot(
    index="Model",
    columns="Fold",
    values="AP"
)

print("\n=== 모델별 교차 검증 AP ===")

print(
    fold_ap_table
    .round(4)
    .to_string()
)


# 교차 검증 구간별 데이터 구성 확인
fold_distribution = multi_fold_df[
    multi_fold_df["Model"] == "Baseline"
]

print("\n=== 교차 검증 구간별 데이터 분포 ===")

print(
    fold_distribution[
        [
            "Fold",
            "Train_Samples",
            "Train_Anomaly",
            "Val_Samples",
            "Val_Anomaly",
            "Anomaly_Rate"
        ]
    ].round(4).to_string(index=False)
)

print("\n다중 시계열 AI 재학습 완료")
# 51. 핵심 학습 변수 선정 V4.3
print("\n=== 핵심 학습 변수 선정 ===")

target = "grip_lost"

base_columns = multi_feature_sets["Baseline_W15"]

feature_sizes = [20, 40, 60, 124]

selection_results = []
selection_fold_results = []


def create_selection_model():

    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )


# 52. 교차 검증 내부에서 핵심 변수 선정
for fold, (train_idx, val_idx) in enumerate(
    cv_splits, start=1
):

    print(f"\n=== Fold {fold} 핵심 변수 분석 ===")

    fold_train = train_multi_df[
        train_multi_df["cycle"].isin(
            ordered_cycles[train_idx]
        )
    ]

    fold_val = train_multi_df[
        train_multi_df["cycle"].isin(
            ordered_cycles[val_idx]
        )
    ]

    y_train = fold_train[target].astype(int)
    y_val = fold_val[target].astype(int)

    # 학습 데이터만 이용하여 변수 중요도 계산
    ranking_model = create_selection_model()

    ranking_model.fit(
        fold_train[base_columns],
        y_train
    )

    importance = pd.Series(
        ranking_model.feature_importances_,
        index=base_columns
    ).sort_values(ascending=False)

    # 변수 개수별 성능 비교
    for k in feature_sizes:

        if k == len(base_columns):
            selected_columns = base_columns.copy()
            model = ranking_model

        else:
            selected_columns = (
                importance.head(k).index.tolist()
            )

            model = create_selection_model()

            model.fit(
                fold_train[selected_columns],
                y_train
            )

        probability = model.predict_proba(
            fold_val[selected_columns]
        )[:, 1]

        ap = average_precision_score(
            y_val, probability
        )

        selection_fold_results.append({
            "Features": k,
            "Fold": fold,
            "AP": ap
        })

        print(
            "학습 변수:", k,
            "AP:", round(ap, 4)
        )


# 53. 핵심 변수 구성별 성능 비교
selection_fold_df = pd.DataFrame(
    selection_fold_results
)

selection_comparison_df = (
    selection_fold_df.groupby("Features")["AP"]
    .agg(
        CV_AP="mean",
        CV_STD=lambda x: x.std(ddof=0),
        Min_AP="min",
        Max_AP="max"
    )
    .reset_index()
    .sort_values("CV_AP", ascending=False)
)

print("\n=== 핵심 변수 선정 성능 비교 ===")

print(
    selection_comparison_df
    .round(4)
    .to_string(index=False)
)

# 교차 검증 평균 AP 기준 최적 변수 수
best_feature_count = int(
    selection_comparison_df.iloc[0]["Features"]
)

print("\n선정된 학습 변수 수:", best_feature_count)


# 54. 전체 학습 데이터로 핵심 변수 확정
ranking_model = create_selection_model()

ranking_model.fit(
    train_multi_df[base_columns],
    train_multi_df[target].astype(int)
)

grip_importance = pd.Series(
    ranking_model.feature_importances_,
    index=base_columns
).sort_values(ascending=False)

if best_feature_count == len(base_columns):

    selected_grip_columns = base_columns.copy()
    selected_grip_model = ranking_model

else:

    selected_grip_columns = (
        grip_importance
        .head(best_feature_count)
        .index.tolist()
    )

    selected_grip_model = create_selection_model()

    selected_grip_model.fit(
        train_multi_df[selected_grip_columns],
        train_multi_df[target].astype(int)
    )

print("\n=== 핵심 학습 변수 TOP 20 ===")
print(grip_importance.head(20).round(6))


# 55. 선정 모델 검증 데이터 성능 확인
y_true = val_multi_df[target].astype(int)

probability = selected_grip_model.predict_proba(
    val_multi_df[selected_grip_columns]
)[:, 1]

print("\n=== 핵심 변수 기반 AI 성능 ===")

print("학습 변수 수:", len(selected_grip_columns))

print(
    "Validation AP:",
    average_precision_score(y_true, probability)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_true, probability)
)

print("\n핵심 학습 변수 선정 완료")
# 56. 파지 실패 특화 AI 최적화 V4.4
print("\n=== 파지 실패 특화 AI 최적화 ===")

target = "grip_lost"

grip_candidates = {

    "RF_Baseline": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "RF_Optimized_A": RandomForestClassifier(
        n_estimators=300,
        max_depth=10,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "RF_Optimized_B": RandomForestClassifier(
        n_estimators=300,
        max_depth=16,
        min_samples_leaf=3,
        max_features=0.5,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ),

    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=10,
        class_weight="balanced",
        early_stopping=False,
        random_state=42
    )
}

grip_optimized_models = {}
grip_optimized_results = []

# 57. 시계열 교차 검증
for name, estimator in grip_candidates.items():

    print(f"\n=== {name} 학습 ===")

    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(
        cv_splits, start=1
    ):

        fold_train = train_multi_df[
            train_multi_df["cycle"].isin(
                ordered_cycles[train_idx]
            )
        ]

        fold_val = train_multi_df[
            train_multi_df["cycle"].isin(
                ordered_cycles[val_idx]
            )
        ]

        # 시간 순서 검증
        assert (
            fold_train["Timestamp"].max()
            < fold_val["Timestamp"].min()
        )

        y_train = fold_train[target].astype(int)
        y_val = fold_val[target].astype(int)

        assert y_train.nunique() == 2
        assert y_val.nunique() == 2

        # 독립 모델 생성
        model = clone(estimator)

        # AI 학습
        model.fit(
            fold_train[selected_grip_columns],
            y_train
        )

        probability = model.predict_proba(
            fold_val[selected_grip_columns]
        )[:, 1]

        ap = average_precision_score(
            y_val, probability
        )

        fold_scores.append(ap)

        print(f"Fold {fold} AP:", round(ap, 4))

    # 전체 학습 데이터로 재학습
    model = clone(estimator)

    model.fit(
        train_multi_df[selected_grip_columns],
        train_multi_df[target].astype(int)
    )

    grip_optimized_models[name] = model

    # 별도 검증 데이터 성능
    y_true = val_multi_df[target].astype(int)

    probability = model.predict_proba(
        val_multi_df[selected_grip_columns]
    )[:, 1]

    grip_optimized_results.append({
        "Model": name,
        "CV_AP": np.mean(fold_scores),
        "CV_STD": np.std(fold_scores),
        "Min_AP": np.min(fold_scores),
        "Validation_AP": average_precision_score(
            y_true, probability
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probability
        )
    })


# 58. 최적화 모델 성능 비교
grip_optimized_df = pd.DataFrame(
    grip_optimized_results
).sort_values(
    "CV_AP", ascending=False
)

print("\n=== 파지 실패 AI 최적화 결과 ===")

print(
    grip_optimized_df
    .round(4)
    .to_string(index=False)
)

# 교차 검증 평균 AP 기준 모델 선정
best_grip_name = grip_optimized_df.iloc[0]["Model"]

best_grip_model = grip_optimized_models[
    best_grip_name
]

print("\n선정 모델:", best_grip_name)


# 59. 선정 모델의 판단 기준 및 성능 확인
y_true = val_multi_df[target].astype(int)

probability = best_grip_model.predict_proba(
    val_multi_df[selected_grip_columns]
)[:, 1]

precision, recall, thresholds = (
    precision_recall_curve(
        y_true, probability
    )
)

f1_scores = (
    2 * precision[:-1] * recall[:-1]
    / (precision[:-1] + recall[:-1] + 1e-10)
)

best_grip_threshold = thresholds[
    np.argmax(f1_scores)
]

prediction = (
    probability >= best_grip_threshold
).astype(int)

print("\n=== 파지 실패 개선 AI 성능 ===")

print("선정 알고리즘:", best_grip_name)
print("학습 변수:", len(selected_grip_columns))
print("판단 기준:", best_grip_threshold)

print("AP:", average_precision_score(
    y_true, probability
))

print("ROC-AUC:", roc_auc_score(
    y_true, probability
))

print(classification_report(
    y_true,
    prediction,
    labels=[0, 1],
    target_names=["Normal", "Anomaly"],
    zero_division=0
))

print("혼동 행렬:")

print(confusion_matrix(
    y_true,
    prediction,
    labels=[0, 1]
))

print("\n파지 실패 특화 AI 최적화 완료")
# 60. AI 모델 저장 및 버전 관리
from pathlib import Path
import joblib
import sklearn
import sys

print("\n=== SmartFactory-AI 모델 저장 ===")

# 저장 폴더 생성
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

# 공통 모델 정보
common_metadata = {
    "project": "SmartFactory-AI",
    "task": "Current equipment anomaly classification",
    "sensor_columns": sensor_columns.copy(),
    "python_version": sys.version,
    "sklearn_version": sklearn.__version__,
    "pandas_version": pd.__version__,
    "numpy_version": np.__version__
}

# 기존 독립 평가 모델 보존
baseline_bundle = {
    **common_metadata,

    "version": "V3.2",

    "models": final_members,

    "thresholds": final_thresholds,

    "model_versions": final_versions,

    "feature_columns": v21_feature_columns,

    "evaluation_status": "Held-out evaluated prototype"
}

joblib.dump(
    baseline_bundle,
    "models/smartfactory_v3.joblib",
    compress=3
)

# 개선 후보 모델 구성
improved_members = {
    "Robot_ProtectiveStop": final_members[
        "Robot_ProtectiveStop"
    ],

    "grip_lost": [
        (
            best_grip_model,
            selected_grip_columns
        )
    ]
}

improved_thresholds = {
    "Robot_ProtectiveStop": final_thresholds[
        "Robot_ProtectiveStop"
    ],

    "grip_lost": best_grip_threshold
}

improved_versions = {
    "Robot_ProtectiveStop": "HistGradientBoosting",
    "grip_lost": "RF_MultiWindow_V4.4"
}

# 개선 AI 모델 패키지
improved_bundle = {
    **common_metadata,

    "version": "V4.4",

    "models": improved_members,

    "thresholds": improved_thresholds,

    "model_versions": improved_versions,

    "feature_columns": selected_grip_columns,

    "evaluation_status": "Experimental candidate",

    "independent_test_completed": False
}

joblib.dump(
    improved_bundle,
    "models/smartfactory_v4.joblib",
    compress=3
)

print("V3.2 기존 AI 모델 저장 완료")
print("V4.4 개선 AI 모델 저장 완료")


# 61. AI 개발 실험 결과 저장
print("\n=== AI 개발 실험 결과 저장 ===")

report_tables = {
    "validation_results": ensemble_comparison_df,
    "original_test_results": final_test_df,
    "grip_ablation_results": grip_ablation_df,
    "multiwindow_results": multi_comparison_df,
    "multiwindow_fold_results": multi_fold_df,
    "feature_selection_results": selection_comparison_df,
    "grip_optimization_results": grip_optimized_df
}

for name, table in report_tables.items():

    table.to_csv(
        f"reports/{name}.csv",
        index=(name == "grip_ablation_results"),
        encoding="utf-8-sig"
    )

    print("저장 완료:", name)


# 62. 저장된 AI 모델 작동 검증
print("\n=== 저장된 AI 모델 작동 검증 ===")

for filename, original_bundle in [
    ("smartfactory_v3.joblib", baseline_bundle),
    ("smartfactory_v4.joblib", improved_bundle)
]:

    path = Path("models") / filename

    loaded_bundle = joblib.load(path)

    print("\n모델 파일:", filename)
    print("프로젝트:", loaded_bundle["project"])
    print("버전:", loaded_bundle["version"])

    print(
        "파일 크기:",
        round(path.stat().st_size / 1024 ** 2, 2),
        "MB"
    )

    for target, members in loaded_bundle["models"].items():

        original_scores = np.mean(
            [
                model.predict_proba(
                    val_multi_df[columns]
                )[:, 1]

                for model, columns
                in original_bundle["models"][target]
            ],
            axis=0
        )

        loaded_scores = np.mean(
            [
                model.predict_proba(
                    val_multi_df[columns]
                )[:, 1]

                for model, columns in members
            ],
            axis=0
        )

        identical = np.allclose(
            original_scores,
            loaded_scores,
            rtol=0,
            atol=1e-12
        )

        print("\n분석 대상:", target)
        print("AI 추론 결과 일치:", identical)

        assert identical, "저장 모델 추론 결과 불일치"

print("\nSmartFactory-AI 모델 저장 및 검증 완료")
# 63. 특성 공학 모듈 작동 검증
from features import build_features

print("\n=== 특성 공학 모듈 검증 ===")

module_features = build_features(
    val_df,
    sensor_columns
)

# 기존 특성 공학 결과
reference = val_multi_df.sort_values("Timestamp")

# 데이터 순서 일치 확인
assert module_features.index.equals(reference.index)

# 기존 124개 학습 변수와 비교
check_columns = selected_grip_columns

assert np.isfinite(
    module_features[check_columns]
).all().all()

identical = np.allclose(
    module_features[check_columns].to_numpy(),
    reference[check_columns].to_numpy(),
    rtol=0,
    atol=1e-10
)

print("학습 변수 수:", len(check_columns))
print("기존 특성 공학 결과 일치:", identical)

assert identical, "특성 공학 결과 불일치"

print("\n특성 공학 모듈 검증 완료")
