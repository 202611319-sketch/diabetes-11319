import streamlit as st
import pandas as pd
import joblib

# -----------------------------
# 1. 모델 불러오기
# -----------------------------
# 제공해주신 피클 파일 이름('dangnue.pkl')에 맞춰 모델을 로드합니다.
model = joblib.load("dangnue.pkl")

# -----------------------------
# 2. Streamlit UI 설정
# -----------------------------
st.set_page_config(
    page_title="당뇨병 발병 여부 예측",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 당뇨병 발병 여부 예측 프로그램")
st.markdown("사용자의 신체 및 건강 정보를 입력하면 당뇨병 발병 여부를 예측해 줍니다.")

st.divider()

# -----------------------------
# 3. 사용자 데이터 입력창 (2열 배치)
# -----------------------------
col1, col2 = st.columns(2)

with col1:
    preg = st.number_input("임신횟수 입력", min_value=0, value=1, step=1)
    glucose = st.number_input("포도당수치(혈당) 입력", min_value=0.0, value=100.0, step=1.0)
    bp = st.number_input("혈압 입력", min_value=0.0, value=70.0, step=1.0)
    skin = st.number_input("피부두께 입력", min_value=0.0, value=20.0, step=1.0)

with col2:
    insulin = st.number_input("인슐린수치 입력", min_value=0.0, value=80.0, step=1.0)
    bmi = st.number_input("체질량지수(BMI) 입력", min_value=0.0, value=25.0, step=0.1)
    dpf = st.number_input("당뇨가족력지수 입력", min_value=0.0, value=0.5, step=0.01)
    age = st.number_input("나이 입력", min_value=0, value=30, step=1)

st.divider()

# -----------------------------
# 4. 예측 수행 및 결과 출력
# -----------------------------
if st.button("🔍 당뇨병 발병 여부 예측하기", use_container_width=True):

    # 주피터 노트북에 선언된 모델의 학습 컬럼명 순서와 완벽히 일치하게 데이터프레임을 생성합니다.
    input_data = pd.DataFrame(
        [[preg, glucose, bp, skin, insulin, bmi, dpf, age]],
        columns=['임신횟수', '포도당수치', '혈압', '피부두께', '인슐린수치', '체질량지수', '당뇨가족력지수', '나이']
    )

    # 예측 수행
    predicted = model.predict(input_data)
    prob = model.predict_proba(input_data)

    # 당뇨병(1클래스) 발병 확률 계산 (백분율)
    diabetes_prob = prob[0][1] * 100

    st.subheader("📊 예측 결과")

    # 결과 메시지 출력
    if predicted[0] == 1:
        st.error(f"⚠️ 당뇨병 발병 위험군에 속할 가능성이 높습니다.")
    else:
        st.success(f"✅ 당뇨병 발병 위험이 낮고 정상일 가능성이 높습니다.")

    # 직관적인 게이지 표시를 위한 메트릭 및 프로그레스바
    st.metric(
        label="당뇨 발병 확률",
        value=f"{diabetes_prob:.1f}%"
    )
    st.progress(int(diabetes_prob))

    # 입력된 데이터 확인용 아코디언 컴포넌트
    with st.expander("입력된 데이터 확인"):
        st.dataframe(input_data)