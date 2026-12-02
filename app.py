import streamlit as st
import pandas as pd
import altair as alt

from inference import BASE_DIR, load_model, run_inference
from preprocessing import load_data


# 1. 기본 화면 설정
st.set_page_config(
    page_title="SmartFactory-AI",
    page_icon="⚙️",
    layout="wide"
)

alt.data_transformers.disable_max_rows()

st.markdown("""
<style>
[data-testid="stMetricValue"] {
    font-size: 28px;
}
[data-testid="stMetric"] {
    border: 1px solid rgba(128,128,128,0.25);
    padding: 16px;
    border-radius: 10px;
}
.block-container {
    padding-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

st.title("⚙️ SmartFactory-AI")

st.caption(
    "INDUSTRIAL ROBOT ANOMALY DETECTION SYSTEM"
)

st.markdown(
    "산업용 자동화 로봇 다변량 센서 기반 이상 진단 시스템"
)


# 2. AI 모델 관리
@st.cache_resource
def get_model(version):
    return load_model(version)


st.sidebar.header("시스템 설정")

version = st.sidebar.selectbox(
    "AI 모델 버전",
    ["V3.2", "V4.4"]
)

if version == "V3.2":
    st.sidebar.info("독립 평가 완료 모델")
else:
    st.sidebar.warning(
        "실험용 개선 후보 모델\n\n"
        "신규 독립 평가 미완료"
    )

source = st.sidebar.radio(
    "데이터 입력 방식",
    ["기본 데이터 사용", "파일 업로드"]
)

uploaded_file = None

if source == "파일 업로드":

    uploaded_file = st.sidebar.file_uploader(
        "센서 데이터 업로드",
        type=["xlsx", "csv"]
    )

    if uploaded_file is None:
        st.info("분석할 센서 데이터를 업로드해 주세요.")
        st.stop()


# 3. 데이터 자동 분석
try:

    bundle = get_model(version)

    if source == "기본 데이터 사용":

        raw_data = load_data(
            BASE_DIR / "data/dataset_02052023.xlsx"
        )

    else:
        raw_data = load_data(uploaded_file)

    with st.spinner("AI 센서 데이터 분석 중..."):

        result, summary = run_inference(
            raw_data,
            bundle
        )

except Exception as error:

    st.error(f"분석 오류: {error}")
    st.stop()


st.sidebar.success("AI 추론 엔진 작동 완료")

st.sidebar.write("모델 버전:", version)
st.sidebar.write("센서 변수:", summary["sensor_count"])
st.sidebar.write("작업 사이클:", summary["cycle_count"])


# 4. 종합 분석 결과
st.divider()

st.subheader("01. 종합 진단 현황")

c1, c2 = st.columns(2)

c1.metric(
    "전체 분석 기록 (건)",
    f"{summary['clean_count']:,}"
)

c2.metric(
    "정상 판단 (건)",
    f"{summary['normal_count']:,}"
)

c3, c4 = st.columns(2)

c3.metric(
    "이상 판단 (건)",
    f"{summary['anomaly_count']:,}"
)

c4.metric(
    "이상 판단 비율",
    f"{summary['anomaly_rate']:.2f}%"
)

st.progress(summary["anomaly_rate"] / 100)

st.caption(
    "이상 판단 비율은 AI 분류 결과이며 "
    "실제 설비 불량률을 의미하지 않습니다."
)

st.caption(
    f"원본: {summary['original_count']:,}건 | "
    f"제거: {summary['removed_count']:,}건 | "
    f"작업 사이클: {summary['cycle_count']:,}개"
)


# 5. 이상 유형별 분석
st.divider()

st.subheader("02. 이상 유형별 분석")

stop_count = int(
    result["Robot_ProtectiveStop_prediction"].sum()
)

grip_count = int(
    result["grip_lost_prediction"].sum()
)

c1, c2 = st.columns(2)

c1.metric("보호 정지 이상 판단", f"{stop_count:,}")
c2.metric("파지 실패 이상 판단", f"{grip_count:,}")

st.caption(
    "이상 유형별 판단 기록은 중복될 수 있습니다."
)


# 6. 작업 사이클 선택
st.divider()

st.subheader("03. 작업 사이클 분석")

cycles = sorted(
    result["cycle"].unique().tolist()
)

selected_cycle = st.selectbox(
    "분석할 작업 사이클",
    ["전체"] + cycles
)

if selected_cycle == "전체":
    view = result.copy()
else:
    view = result[
        result["cycle"] == selected_cycle
    ].copy()

st.caption(f"선택 구간 측정 기록: {len(view):,}건")


# 7. 연속 측정 구간 구분
view = view.sort_values("Timestamp")

time_gap = (
    view["Timestamp"]
    .diff()
    .dt.total_seconds()
)

view["Segment"] = (
    view["cycle"].ne(view["cycle"].shift())
    | time_gap.gt(3)
    | time_gap.le(0)
    | view["Num"].diff().ne(1)
).cumsum()

# 큰 파일에서 그래프 렌더링 부담 제한
plot_data = view.tail(20000).copy()

if len(view) > len(plot_data):
    st.caption(
        "그래프는 최근 20,000개 측정 기록을 표시합니다. "
        "집계와 다운로드에는 전체 데이터가 사용됩니다."
    )


# 8. AI 판단 점수 그래프
def make_score_chart(data, column, threshold):

    line = alt.Chart(data).mark_line(
        color="#2563eb",
        strokeWidth=1.5
    ).encode(
        x=alt.X(
            "Timestamp:T",
            title="측정 시간 (UTC)",
            scale=alt.Scale(type="utc")
        ),
        y=alt.Y(
            f"{column}:Q",
            title="AI 판단 점수",
            scale=alt.Scale(domain=[0, 1])
        ),
        detail="Segment:N",
        tooltip=[
            "Timestamp:T",
            "cycle:Q",
            alt.Tooltip(
                f"{column}:Q",
                format=".4f"
            )
        ]
    )

    threshold_data = pd.DataFrame({
        "Threshold": [float(threshold)]
    })

    threshold_line = alt.Chart(
        threshold_data
    ).mark_rule(
        color="#DC2626",
        strokeDash=[6, 4],
        strokeWidth=2
    ).encode(
        y="Threshold:Q"
    )

    anomaly_points = alt.Chart(
        data[data[column] >= threshold]
    ).mark_circle(
        color="#DC2626",
        size=15,
        opacity=0.6
    ).encode(
        x="Timestamp:T",
        y=f"{column}:Q"
    )

    return (
        line + threshold_line + anomaly_points
    ).properties(
        height=270
    ).interactive()


st.subheader("04. AI 이상 판단 점수")

st.markdown("**보호 정지 AI**")

st.altair_chart(
    make_score_chart(
        plot_data,
        "Robot_ProtectiveStop_score",
        bundle["thresholds"]["Robot_ProtectiveStop"]
    )
)

st.markdown("**파지 실패 AI**")

st.altair_chart(
    make_score_chart(
        plot_data,
        "grip_lost_score",
        bundle["thresholds"]["grip_lost"]
    )
)

st.caption(
    "파란색: AI 판단 점수 | "
    "빨간색 점선: 판단 기준 | "
    "빨간색 점: 이상 판단 기록"
)

st.caption(
    "측정 공백 구간은 연결하지 않습니다. "
    "AI 점수는 실제 고장 확률을 의미하지 않습니다."
)


# 9. 센서 데이터 분석
st.divider()

st.subheader("05. 센서 데이터 분석")

sensor_names = {}

for col in bundle["sensor_columns"]:

    if col.startswith("Current_"):
        sensor_names[col] = (
            f"{col.split('_')[-1]} 관절 전류"
        )

    elif col.startswith("Temperature_"):
        sensor_names[col] = (
            f"{col.split('_')[-1]} 온도"
        )

    elif col.startswith("Speed_"):
        sensor_names[col] = (
            f"{col.split('_')[-1]} 관절 속도"
        )

    elif col == "Tool_current":
        sensor_names[col] = "공구 전류"

    else:
        sensor_names[col] = col


selected_sensor = st.selectbox(
    "분석할 센서",
    bundle["sensor_columns"],
    format_func=lambda x: sensor_names[x]
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "최솟값",
    f"{view[selected_sensor].min():.2f}"
)

c2.metric(
    "평균값",
    f"{view[selected_sensor].mean():.2f}"
)

c3.metric(
    "최댓값",
    f"{view[selected_sensor].max():.2f}"
)

sensor_chart = alt.Chart(
    plot_data
).mark_line(
    color="#0891B2",
    strokeWidth=1.5
).encode(
    x=alt.X(
        "Timestamp:T",
        title="측정 시간 (UTC)",
        scale=alt.Scale(type="utc")
    ),
    y=alt.Y(
        f"{selected_sensor}:Q",
        title=sensor_names[selected_sensor],
        scale=alt.Scale(zero=False)
    ),
    detail="Segment:N",
    tooltip=[
        "Timestamp:T",
        alt.Tooltip(
            f"{selected_sensor}:Q",
            format=".4f"
        )
    ]
).properties(
    height=300
).interactive()

st.altair_chart(sensor_chart)


# 10. 상세 진단 결과
st.divider()

st.subheader("06. AI 상세 진단 결과")

anomaly_only = st.checkbox(
    "이상 판단 기록만 표시"
)

display_data = view.copy()

if anomaly_only:

    display_data = display_data[
        display_data["Overall_Anomaly"] == 1
    ]

display_columns = {
    "Num": "기록 번호",
    "Timestamp": "측정 시간 (UTC)",
    "cycle": "사이클",
    "Robot_ProtectiveStop_score": "보호 정지 점수",
    "Robot_ProtectiveStop_status": "보호 정지 상태",
    "grip_lost_score": "파지 실패 점수",
    "grip_lost_status": "파지 실패 상태",
    "Overall_Status": "종합 상태"
}

table = display_data[
    list(display_columns.keys())
].rename(
    columns=display_columns
).copy()

table["측정 시간 (UTC)"] = (
    table["측정 시간 (UTC)"]
    .dt.strftime("%Y-%m-%d %H:%M:%S.%f")
    .str[:-3]
)

table = table.round({
    "보호 정지 점수": 4,
    "파지 실패 점수": 4
})

for col in [
    "보호 정지 상태",
    "파지 실패 상태",
    "종합 상태"
]:
    table[col] = table[col].replace({
        "Normal": "정상",
        "Anomaly": "이상"
    })

st.caption(f"조회 결과: {len(table):,}건")

st.dataframe(
    table,
    hide_index=True
)


# 11. 분석 결과 다운로드
st.divider()

st.subheader("07. 분석 보고서 다운로드")

anomaly_report = result[
    result["Overall_Anomaly"] == 1
][list(display_columns.keys())].rename(
    columns=display_columns
).copy()

for col in [
    "보호 정지 상태",
    "파지 실패 상태",
    "종합 상태"
]:
    anomaly_report[col] = anomaly_report[col].replace({
        "Normal": "정상",
        "Anomaly": "이상"
    })

anomaly_report = anomaly_report.round({
    "보호 정지 점수": 4,
    "파지 실패 점수": 4
})

c1, c2 = st.columns(2)

with c1:

    st.download_button(
        "전체 분석 데이터 다운로드",
        data=result.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=f"SmartFactory_{version}_Full.csv",
        mime="text/csv"
    )

with c2:

    st.download_button(
        "이상 진단 보고서 다운로드",
        data=anomaly_report.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name=f"SmartFactory_{version}_Anomaly.csv",
        mime="text/csv"
    )


# 12. AI 모델 성능 정보
st.divider()

st.subheader("08. AI 모델 성능 및 검증 정보")

with st.expander(
    "V3.2 독립 평가 성능",
    expanded=False
):

    report = pd.read_csv(
        BASE_DIR / "reports/original_test_results.csv"
    )

    report = report[
        [
            "Target",
            "Accuracy",
            "AP",
            "ROC-AUC",
            "Precision",
            "Recall",
            "F1",
            "FPR"
        ]
    ].copy()

    report["Target"] = report["Target"].replace({
        "Robot_ProtectiveStop": "보호 정지",
        "grip_lost": "파지 실패"
    })

    for col in report.columns[1:]:
        report[col] = (
            report[col] * 100
        ).map(lambda x: f"{x:.2f}%")

    st.dataframe(report, hide_index=True)

    st.caption("독립 평가 데이터 1,887건 기준")

    st.warning(
        "V3.2 파지 실패 모델의 독립 평가 "
        "탐지율은 25.45%입니다. "
        "추가적인 성능 개선 및 검증이 필요합니다."
    )

if version == "V4.4":

    st.info(
        "V4.4는 파지 실패 개선 실험 모델입니다. "
        "보호 정지 모델은 V3.2와 동일하며, "
        "개선된 파지 실패 모델의 신규 독립 평가는 "
        "아직 완료되지 않았습니다."
    )


with st.expander("AI 시스템 상세 정보"):

    st.write("프로젝트:", bundle["project"])
    st.write("모델 버전:", bundle["version"])
    st.write("평가 상태:", bundle["evaluation_status"])

    for target, members in bundle["models"].items():

        st.markdown(f"**{target}**")

        st.write(
            "알고리즘:",
            bundle["model_versions"][target]
        )

        st.write("결합 모델 수:", len(members))

        st.write(
            "판단 기준:",
            bundle["thresholds"][target]
        )


st.divider()

st.caption(
    "SmartFactory-AI | Machine Learning Prototype"
)

st.info(
    "본 시스템은 산업용 로봇 센서 데이터 기반 "
    "이상 상태 분류 프로토타입입니다. "
    "실제 설비 안전 제어나 고장 사전 예측을 "
    "보장하지 않습니다."
)
