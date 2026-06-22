# -*- coding: utf-8 -*-
"""
국내 주식 10개 데이터 기반 Streamlit 대시보드
- 실제 데이터는 yfinance(한국거래소 .KS 티커)로 조회
- 네트워크 불가 시 결정론적 샘플 데이터로 자동 폴백
실행:  streamlit run app.py
"""
import datetime as dt

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------- #
# 종목 정의 (코드 / 한글명 / yfinance 티커 / 섹터)
# --------------------------------------------------------------------------- #
STOCKS = {
    "005930": {"name": "삼성전자",        "ticker": "005930.KS", "sector": "반도체"},
    "000660": {"name": "SK하이닉스",      "ticker": "000660.KS", "sector": "반도체"},
    "373220": {"name": "LG에너지솔루션",  "ticker": "373220.KS", "sector": "2차전지"},
    "207940": {"name": "삼성바이오로직스","ticker": "207940.KS", "sector": "바이오"},
    "005380": {"name": "현대차",          "ticker": "005380.KS", "sector": "자동차"},
    "000270": {"name": "기아",            "ticker": "000270.KS", "sector": "자동차"},
    "035420": {"name": "NAVER",          "ticker": "035420.KS", "sector": "인터넷"},
    "035720": {"name": "카카오",          "ticker": "035720.KS", "sector": "인터넷"},
    "005490": {"name": "POSCO홀딩스",     "ticker": "005490.KS", "sector": "철강"},
    "068270": {"name": "셀트리온",        "ticker": "068270.KS", "sector": "바이오"},
}

# 폴백 샘플 데이터 생성을 위한 기준 시작가 (원)
BASE_PRICE = {
    "005930": 60000, "000660": 130000, "373220": 400000, "207940": 800000,
    "005380": 240000, "000270": 110000, "035420": 200000, "035720": 45000,
    "005490": 400000, "068270": 180000,
}

NAME_TO_CODE = {v["name"]: k for k, v in STOCKS.items()}


# --------------------------------------------------------------------------- #
# 데이터 로딩
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False, ttl=3600)
def load_prices(start: dt.date, end: dt.date) -> tuple[pd.DataFrame, str]:
    """모든 종목의 종가 DataFrame(index=날짜, columns=종목코드)을 반환.

    반환: (가격 DataFrame, 데이터 출처 문자열)
    """
    # 1) 실제 데이터 시도
    try:
        import yfinance as yf

        tickers = [s["ticker"] for s in STOCKS.values()]
        raw = yf.download(
            tickers, start=start, end=end, progress=False, auto_adjust=True
        )
        close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
        # 티커 -> 코드 매핑
        tk_to_code = {s["ticker"]: c for c, s in STOCKS.items()}
        close = close.rename(columns=tk_to_code)
        close = close[[c for c in STOCKS if c in close.columns]].dropna(how="all")
        if not close.empty and close.shape[1] >= 1:
            return close.ffill().bfill(), "실시간 (yfinance)"
    except Exception:
        pass

    # 2) 폴백: 결정론적 랜덤워크 샘플
    return _sample_prices(start, end), "샘플 데이터 (오프라인)"


def _sample_prices(start: dt.date, end: dt.date) -> pd.DataFrame:
    """재현 가능한(시드 고정) 랜덤워크 기반 가격 데이터."""
    idx = pd.bdate_range(start=start, end=end)
    rng = np.random.default_rng(20260622)
    data = {}
    for i, (code, base) in enumerate(BASE_PRICE.items()):
        # 종목별 약간 다른 변동성/추세
        drift = 0.0003 + (i - 5) * 0.00004
        vol = 0.012 + (i % 3) * 0.004
        rets = rng.normal(drift, vol, len(idx))
        prices = base * np.exp(np.cumsum(rets))
        data[code] = np.round(prices, 0)
    return pd.DataFrame(data, index=idx)


def to_long(prices: pd.DataFrame) -> pd.DataFrame:
    """wide -> long 변환 + 종목명 컬럼."""
    long = prices.rename_axis("date").reset_index().melt(
        id_vars="date", var_name="code", value_name="close"
    )
    long["name"] = long["code"].map(lambda c: STOCKS[c]["name"])
    long["sector"] = long["code"].map(lambda c: STOCKS[c]["sector"])
    return long


# --------------------------------------------------------------------------- #
# 페이지 설정 & 사이드바
# --------------------------------------------------------------------------- #
st.set_page_config(page_title="국내 주식 대시보드", page_icon="📈", layout="wide")

st.title("📈 국내 주식 10선 대시보드")
st.caption("삼성전자 · SK하이닉스 · LG엔솔 · 삼성바이오 · 현대차 · 기아 · NAVER · 카카오 · POSCO · 셀트리온")

with st.sidebar:
    st.header("⚙️ 설정")
    today = dt.date(2026, 6, 22)
    default_start = today - dt.timedelta(days=365)
    date_range = st.date_input(
        "조회 기간",
        value=(default_start, today),
        max_value=today,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
    else:
        start, end = default_start, today

    sel_names = st.multiselect(
        "종목 선택",
        options=[s["name"] for s in STOCKS.values()],
        default=[s["name"] for s in STOCKS.values()],
    )
    norm = st.toggle("기준일=100 정규화 비교", value=True)
    st.divider()
    st.caption("데이터: yfinance(실시간) / 오프라인 시 샘플")

sel_codes = [NAME_TO_CODE[n] for n in sel_names] or list(STOCKS.keys())

# --------------------------------------------------------------------------- #
# 데이터 로드
# --------------------------------------------------------------------------- #
with st.spinner("데이터 불러오는 중..."):
    prices_all, source = load_prices(start, end + dt.timedelta(days=1))

prices = prices_all[[c for c in sel_codes if c in prices_all.columns]]

if prices.empty:
    st.error("표시할 데이터가 없습니다. 기간 또는 종목을 다시 선택하세요.")
    st.stop()

badge = "🟢" if "실시간" in source else "🟡"
st.info(f"{badge} 데이터 출처: **{source}**  ·  기간: {prices.index.min():%Y-%m-%d} ~ {prices.index.max():%Y-%m-%d}  ·  {prices.shape[0]}거래일")

# --------------------------------------------------------------------------- #
# 요약 지표 (등락률)
# --------------------------------------------------------------------------- #
first = prices.iloc[0]
last = prices.iloc[-1]
change_pct = ((last - first) / first * 100).round(2)

st.subheader("📊 기간 등락률")
cols = st.columns(min(5, len(sel_codes)))
for i, code in enumerate(prices.columns):
    with cols[i % len(cols)]:
        st.metric(
            label=STOCKS[code]["name"],
            value=f"{last[code]:,.0f}원",
            delta=f"{change_pct[code]:+.2f}%",
        )

# --------------------------------------------------------------------------- #
# 탭 구성
# --------------------------------------------------------------------------- #
tab1, tab2, tab3, tab4 = st.tabs(
    ["📈 가격 추이", "🏆 수익률 비교", "🔗 상관관계", "🗂 데이터"]
)

with tab1:
    if norm:
        plot_df = prices / prices.iloc[0] * 100
        ylab = "정규화 가격 (기준일=100)"
    else:
        plot_df = prices
        ylab = "종가 (원)"
    long = plot_df.rename_axis("date").reset_index().melt(
        id_vars="date", var_name="code", value_name="v")
    long["종목"] = long["code"].map(lambda c: STOCKS[c]["name"])
    fig = px.line(long, x="date", y="v", color="종목",
                  labels={"date": "날짜", "v": ylab})
    fig.update_layout(hovermode="x unified", legend_title_text="", height=520)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### 개별 종목 캔들 느낌의 변동 (선택)")
    one = st.selectbox("종목 상세", options=[STOCKS[c]["name"] for c in prices.columns])
    code = NAME_TO_CODE[one]
    s = prices[code]
    ma20 = s.rolling(20).mean()
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=s.index, y=s, name="종가", line=dict(width=1.5)))
    fig2.add_trace(go.Scatter(x=s.index, y=ma20, name="20일 이동평균",
                              line=dict(width=1.5, dash="dash")))
    fig2.update_layout(height=400, hovermode="x unified",
                       yaxis_title="원", legend_title_text="")
    st.plotly_chart(fig2, use_container_width=True)

with tab2:
    rank = change_pct.sort_values(ascending=False).reset_index()
    rank.columns = ["code", "수익률(%)"]
    rank["종목"] = rank["code"].map(lambda c: STOCKS[c]["name"])
    figb = px.bar(rank, x="종목", y="수익률(%)", color="수익률(%)",
                  color_continuous_scale="RdYlGn", text="수익률(%)")
    figb.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    figb.update_layout(height=480, coloraxis_showscale=False)
    st.plotly_chart(figb, use_container_width=True)

    # 변동성(일간 수익률 표준편차, 연율화)
    daily_ret = prices.pct_change().dropna()
    vol_ann = (daily_ret.std() * np.sqrt(252) * 100).round(2)
    stat = pd.DataFrame({
        "종목": [STOCKS[c]["name"] for c in prices.columns],
        "기간수익률(%)": [change_pct[c] for c in prices.columns],
        "연환산변동성(%)": [vol_ann[c] for c in prices.columns],
        "최근종가(원)": [f"{last[c]:,.0f}" for c in prices.columns],
    })
    st.dataframe(stat, use_container_width=True, hide_index=True)

with tab3:
    daily_ret = prices.pct_change().dropna()
    if daily_ret.shape[1] >= 2:
        corr = daily_ret.corr()
        corr.index = [STOCKS[c]["name"] for c in corr.index]
        corr.columns = [STOCKS[c]["name"] for c in corr.columns]
        figc = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                         zmin=-1, zmax=1, aspect="auto")
        figc.update_layout(height=560)
        st.plotly_chart(figc, use_container_width=True)
        st.caption("일간 수익률 기준 상관계수. 1에 가까울수록 함께 움직입니다.")
    else:
        st.info("상관관계 분석은 2개 이상의 종목을 선택해야 합니다.")

with tab4:
    show = prices.copy()
    show.columns = [STOCKS[c]["name"] for c in show.columns]
    show.index.name = "날짜"
    st.dataframe(show.style.format("{:,.0f}"), use_container_width=True)
    csv = show.to_csv().encode("utf-8-sig")
    st.download_button("⬇️ CSV 다운로드", csv,
                       file_name="korea_stocks.csv", mime="text/csv")

st.divider()
st.caption("⚠️ 본 자료는 투자 참고용이며 투자 권유가 아닙니다.")
