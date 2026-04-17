# advisor_app.py — SOXL 전략 AI 조언 앱
# 동파법 v8.0 + 시그마2 기반 실시간 분석 & Claude AI 조언
# Streamlit Cloud 배포 가능 (requirements: streamlit, yfinance, plotly, anthropic)

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# 페이지 설정
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SOXL 전략 AI 조언",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.4rem; font-weight: 700; }
[data-testid="stMetricDelta"] { font-size: 0.85rem; }
.advice-box {
    background: #1a1b2e;
    border-left: 4px solid #7c3aed;
    padding: 16px 20px;
    border-radius: 0 12px 12px 0;
    margin: 8px 0;
}
.signal-green { color: #22c55e; font-weight: bold; }
.signal-red   { color: #ef4444; font-weight: bold; }
.signal-gray  { color: #94a3b8; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# 상수
# ─────────────────────────────────────────────────────────────
LOCAL_PARAMS = {
    'Safe':    {'buy': -0.030, 'sell': 1.05, 'time': 10},
    'Offense': {'buy': -0.015, 'sell': 1.03, 'time': 10},
}
QS_LOW    = 0.80
QS_HIGH   = 1.25
MAX_SLOTS = 7
SIGMA2_K  = 0.65

# ─────────────────────────────────────────────────────────────
# 데이터 로딩 & 지표 계산
# ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=1800, show_spinner=False)
def load_and_calc():
    """SOXL + QQQ 7년치 데이터 로딩 및 모든 지표 계산"""
    soxl = yf.download('SOXL', period='7y', progress=False, auto_adjust=True)
    qqq  = yf.download('QQQ',  period='7y', progress=False, auto_adjust=True)

    df = pd.DataFrame({
        'SOXL': soxl['Close'].squeeze(),
        'QQQ':  qqq['Close'].squeeze(),
    }).dropna()

    # ATH & Drawdown
    df['ATH'] = df['SOXL'].cummax()
    df['DD']  = (df['SOXL'] / df['ATH'] - 1) * 100

    # Daily change %
    df['Chg'] = df['SOXL'].pct_change() * 100

    # ── RSI 헬퍼 ──
    def rsi(s, n=14):
        d = s.diff()
        g = d.clip(lower=0).rolling(n).mean()
        l = (-d.clip(upper=0)).rolling(n).mean()
        return 100 - 100 / (1 + g / l.replace(0, np.nan))

    # QQQ 주간 RSI → 모드 결정
    qqq_w  = df['QQQ'].resample('W-FRI').last()
    wrsi   = rsi(qqq_w, 14)
    df['WeeklyRSI'] = wrsi.reindex(df.index, method='ffill')
    df['Mode'] = np.where(df['WeeklyRSI'] >= 60, 'Offense', 'Safe')

    # QS Strength (SOXL/QQQ 30일 상대강도)
    ratio   = df['SOXL'] / df['QQQ']
    df['QS'] = ratio / ratio.rolling(30).mean()

    # 시그마2 피벗
    ret      = df['SOXL'].pct_change()
    sig2     = ret.rolling(2).std()
    df['Sigma2'] = sig2
    df['Pivot']  = df['SOXL'].shift(1) * (1 + SIGMA2_K * sig2)

    # QQQ vs 5년 log 추세
    df['QQQ_Log']    = np.log(df['QQQ'])
    w = min(1260, len(df))
    df['QQQ_Trend']  = np.exp(df['QQQ_Log'].rolling(w).mean())
    df['QQQ_vsTrend'] = (df['QQQ'] / df['QQQ_Trend'] - 1) * 100

    return df

# ─────────────────────────────────────────────────────────────
# 과거 패턴 매칭
# ─────────────────────────────────────────────────────────────
def find_similar_patterns(df, current_dd, dd_range=5.0, lookahead=40):
    """현재 낙폭과 유사한 역사적 구간을 찾고 이후 수익률 계산"""
    rows = []
    for i in range(len(df) - lookahead - 1):
        d = float(df['DD'].iloc[i])
        if abs(d - current_dd) <= dd_range:
            p0 = float(df['SOXL'].iloc[i])
            row = {
                'date':  df.index[i],
                'price': p0,
                'dd':    d,
                'mode':  df['Mode'].iloc[i],
                'qs':    float(df['QS'].iloc[i]) if not np.isnan(df['QS'].iloc[i]) else 1.0,
            }
            for fwd in [5, 10, 20, 40]:
                j = i + fwd
                row[f'r{fwd}'] = (float(df['SOXL'].iloc[j]) / p0 - 1) * 100 if j < len(df) else np.nan
            rows.append(row)
    return pd.DataFrame(rows) if rows else pd.DataFrame()

def get_paths(df, dates, lookahead=40):
    """유사 구간들의 이후 경로 추출 (100 기준 정규화)"""
    paths = []
    for dt in dates[:25]:
        try:
            i = df.index.get_loc(dt)
            if i + lookahead < len(df):
                p = df['SOXL'].iloc[i:i + lookahead + 1].values.astype(float)
                paths.append(p / p[0] * 100)
        except Exception:
            pass
    return paths

def calc_stats(similar):
    """유사 패턴 통계 계산"""
    if similar.empty:
        return None
    return {
        'n':      len(similar),
        'r5_m':   similar['r5'].mean(),   'r5_p':   (similar['r5'] > 0).mean() * 100,
        'r10_m':  similar['r10'].mean(),  'r10_p':  (similar['r10'] > 0).mean() * 100,
        'r20_m':  similar['r20'].mean(),  'r20_p':  (similar['r20'] > 0).mean() * 100,
        'r40_m':  similar['r40'].mean(),  'r40_p':  (similar['r40'] > 0).mean() * 100,
    }

# ─────────────────────────────────────────────────────────────
# 현재 신호 계산
# ─────────────────────────────────────────────────────────────
def get_signals(df):
    L    = df.iloc[-1]
    mode = str(L['Mode'])
    qs   = float(L['QS'])  if not np.isnan(L['QS'])    else 1.0
    chg  = float(L['Chg']) if not np.isnan(L['Chg'])   else 0.0
    pvt  = float(L['Pivot']) if not np.isnan(L['Pivot']) else float(L['SOXL'])
    price = float(L['SOXL'])

    # QS 라벨 & 배수
    if qs < QS_LOW:
        qs_label, qs_mul = "🔵 약세 (슬롯 ×1.5)", 1.5
    elif qs > QS_HIGH:
        qs_label, qs_mul = "🔴 강세과열 (슬롯 ×0.9, 최대5)", 0.9
    else:
        qs_label, qs_mul = "⚪ 중립 (슬롯 ×1.0)", 1.0

    # 동파법 매수 기준
    params    = LOCAL_PARAMS[mode]
    buy_thr   = params['buy'] * 100
    sell_thr  = (params['sell'] - 1) * 100
    dongpa_buy = chg <= buy_thr

    # 시그마2 신호
    if price < pvt - 0.01:
        s2_sig = f"🟢 매수 신호 (현가 ${price:.2f} < 피벗 ${pvt:.2f})"
        s2_action = 'BUY'
    elif price > pvt + 0.01:
        s2_sig = f"🔴 매도 신호 (현가 ${price:.2f} > 피벗 ${pvt:.2f})"
        s2_action = 'SELL'
    else:
        s2_sig = f"⬜ 중립 (피벗 근처: ${pvt:.2f})"
        s2_action = 'HOLD'

    # 시장 등급 (시그마2)
    qvt = float(L['QQQ_vsTrend'])
    if qvt > 20:    mkt = "🟢 Tier1 강세장"
    elif qvt > 5:   mkt = "🟡 Tier2 보통"
    elif qvt > -10: mkt = "🟠 Tier3 약세"
    else:            mkt = "🔴 Tier4 위험"

    # 낙폭별 매수 용기 레벨
    dd = float(L['DD'])
    if dd > -10:     courage = ("🟢 평상시", "정상 운용 구간")
    elif dd > -20:   courage = ("🟡 경계 진입", "1-2슬롯 준비 시작")
    elif dd > -35:   courage = ("🟠 매수 구간", "슬롯 적극 집행 시점")
    elif dd > -55:   courage = ("🔴 강한 매수", "역사적 최대 매수 기회")
    else:             courage = ("🚨 위기=기회", "전체 슬롯 집중 투입 국면")

    return dict(
        mode=mode, qs=qs, qs_label=qs_label, qs_mul=qs_mul,
        chg=chg, buy_thr=buy_thr, sell_thr=sell_thr,
        dongpa_buy=dongpa_buy,
        pvt=pvt, price=price,
        s2_sig=s2_sig, s2_action=s2_action,
        mkt=mkt, qvt=qvt,
        wrsi=float(L['WeeklyRSI']),
        dd=dd,
        courage=courage,
        eff_max=5 if qs > QS_HIGH else MAX_SLOTS,
    )

# ─────────────────────────────────────────────────────────────
# 하락 시나리오 테이블
# ─────────────────────────────────────────────────────────────
def build_scenario_table(df, current_price, current_dd):
    """추가 하락 시나리오별 역사적 통계"""
    scenarios = []
    for drop_pct in [0, -10, -20, -30, -40, -50]:
        hypo_price = current_price * (1 + drop_pct / 100)
        # 이 가격에서의 ATH 낙폭 (현재 ATH 기준)
        ath = current_price / (1 + current_dd / 100)
        hypo_dd = (hypo_price / ath - 1) * 100

        sim = find_similar_patterns(df, hypo_dd, dd_range=4.0, lookahead=40)
        s   = calc_stats(sim)

        scenarios.append({
            '시나리오': f"현재" if drop_pct == 0 else f"{drop_pct:+.0f}%",
            'SOXL 가격': f"${hypo_price:.2f}",
            'ATH 낙폭': f"{hypo_dd:.1f}%",
            '유사 사례': f"{s['n']}건" if s else "없음",
            '40일 후 평균': f"{s['r40_m']:+.1f}%" if s else "-",
            '양전 확률': f"{s['r40_p']:.0f}%" if s else "-",
        })
    return pd.DataFrame(scenarios)

# ─────────────────────────────────────────────────────────────
# Claude AI 조언 생성
# ─────────────────────────────────────────────────────────────
def get_advice(api_key: str, sig: dict, stats: dict | None, focus: str) -> str:
    try:
        from anthropic import Anthropic
        client = Anthropic(api_key=api_key)

        stats_text = "역사적 유사 패턴 데이터 없음"
        if stats and stats['n'] > 0:
            stats_text = f"""{stats['n']}건의 유사 낙폭 구간 통계:
• 5일 후  평균 {stats['r5_m']:+.1f}%  | 양전 확률 {stats['r5_p']:.0f}%
• 10일 후 평균 {stats['r10_m']:+.1f}% | 양전 확률 {stats['r10_p']:.0f}%
• 20일 후 평균 {stats['r20_m']:+.1f}% | 양전 확률 {stats['r20_p']:.0f}%
• 40일 후 평균 {stats['r40_m']:+.1f}% | 양전 확률 {stats['r40_p']:.0f}%"""

        focus_instructions = {
            "종합 분석":    "두 전략 모두를 균형 있게 다루며 오늘 해야 할 구체적 행동을 제시하세요.",
            "심리 코칭":    "하락 구간에서 매수 원칙을 지키는 심리적 방법에 집중하세요. '더 빠질수록 더 큰 기회'를 역사 데이터로 설득력 있게 뒷받침해주세요.",
            "동파법 집중":  "슬롯 관리, 매수 시점, 현재 모드에서의 최적 행동에 집중하고 오늘 몇 슬롯을 어떻게 운용할지 구체적으로 조언하세요.",
            "시그마2 집중": "피벗 매매 타이밍, 시장 등급 판단, 오늘의 구체적 매매 가격 레벨에 집중하세요.",
        }

        prompt = f"""당신은 SOXL 레버리지 ETF 전문 트레이딩 코치입니다.
사용자는 두 가지 전략으로 SOXL을 매매합니다:
1) 동파법 v8.0: 7슬롯 모멘텀 전략 (Safe/Offense 모드 전환, QS강도 조절)
2) 시그마2: 일일 피벗 매매 (피벗 = 전일가 × (1+0.65×σ₂))

이 전략의 핵심 철학: "하락할수록 더 강하게 매수한다" — 공포를 이기고 기계적으로 집행하는 것이 승패를 가른다.

━━━ 현재 시장 데이터 ({datetime.today().strftime('%Y.%m.%d')}) ━━━
• SOXL 현재가: ${sig['price']:.2f} | 오늘 등락: {sig['chg']:+.2f}%
• ATH 대비 낙폭: {sig['dd']:.1f}%
• 낙폭 단계: {sig['courage'][0]} — {sig['courage'][1]}
• 동파법 모드: {sig['mode']} (QQQ 주간 RSI {sig['wrsi']:.1f})
• 동파법 매수 기준: 오늘 {sig['buy_thr']:.1f}% 이하 하락 → {'✅ 조건 충족!' if sig['dongpa_buy'] else '❌ 미충족'}
• QS 강도: {sig['qs']:.2f} ({sig['qs_label']}) | 유효 최대 슬롯: {sig['eff_max']}개
• 시그마2: {sig['s2_sig']}
• 시장 등급: {sig['mkt']} (QQQ vs 추세: {sig['qvt']:+.1f}%)

━━━ 과거 유사 낙폭 통계 ━━━
{stats_text}

━━━ 조언 중점 ━━━
{focus_instructions.get(focus, focus_instructions['종합 분석'])}

다음 형식으로 한국어 조언을 작성하세요 (마크다운):

## 📍 현재 상황 진단
(데이터 기반으로 현재 낙폭 수준의 역사적 위치를 설명)

## 🎯 오늘의 행동 지침
(각 전략별로 오늘 구체적으로 무엇을 해야 하는지)

## 💪 하락을 기회로 바꾸는 마인드셋
(역사적 데이터를 활용해 두려움을 극복하는 방법)

## ⚠️ 리스크 관리 포인트
(현재 상황에서 반드시 주의할 1-2가지)

따뜻하고 실용적인 코치 톤으로, 500자 내외로 작성하세요."""

        resp = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=1500,
            messages=[{"role": "user", "content": prompt}]
        )
        return resp.content[0].text

    except Exception as e:
        return f"⚠️ API 오류: {str(e)}\n\n사이드바의 API 키를 확인해주세요."

# ─────────────────────────────────────────────────────────────
# Plotly 차트 공통 레이아웃
# ─────────────────────────────────────────────────────────────
CHART_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(15,15,30,0.8)',
    font=dict(color='#cbd5e1', size=11),
    margin=dict(l=10, r=10, t=40, b=10),
    legend=dict(orientation='h', y=1.12, font=dict(size=10)),
)

def apply_grid(fig):
    fig.update_xaxes(gridcolor='#1e293b', zeroline=False)
    fig.update_yaxes(gridcolor='#1e293b', zeroline=False)
    return fig

# ─────────────────────────────────────────────────────────────
# 메인 앱
# ─────────────────────────────────────────────────────────────
def main():

    # ── 사이드바 ──────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚙️ 설정")

        api_key = st.text_input(
            "Anthropic API Key",
            type="password",
            placeholder="sk-ant-...",
            help="Tab 3 'AI 조언' 기능에 필요합니다"
        )

        if st.button("🔄 데이터 새로고침", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        st.divider()
        st.markdown("""
**📌 동파법 v8.0 파라미터**

| 모드 | 매수 기준 | 매도 목표 | 기간 |
|------|---------|---------|------|
| Safe | -3.0% | +5.0% | 10일 |
| Offense | -1.5% | +3.0% | 10일 |

- 최대 7슬롯, 20일 리셋 사이클
- QS < 0.80 → 슬롯 ×1.5 (약세 과매수)
- QS > 1.25 → 슬롯 ×0.9 & 최대5슬롯

**📌 시그마2 파라미터**
- 피벗 = 전일가 × (1 + 0.65 × σ₂)
- 피벗 − 0.01 이하: 매수
- 피벗 + 0.01 이상: 매도
        """)

    # ── 헤더 ─────────────────────────────────────────────────
    st.title("📊 SOXL 전략 AI 조언")
    st.caption("동파법 v8.0 + 시그마2 | 실시간 시장 분석 & 과거 패턴 & Claude AI 조언")

    # ── 데이터 로딩 ───────────────────────────────────────────
    with st.spinner("📡 시장 데이터 수신 중..."):
        df = load_and_calc()

    L, P = df.iloc[-1], df.iloc[-2]
    sig  = get_signals(df)
    dd   = sig['dd']

    # ── 지표 카드 (상단) ──────────────────────────────────────
    soxl_chg = (float(L['SOXL']) / float(P['SOXL']) - 1) * 100
    qqq_chg  = (float(L['QQQ'])  / float(P['QQQ'])  - 1) * 100

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("SOXL",      f"${L['SOXL']:.2f}",  f"{soxl_chg:+.2f}%")
    c2.metric("QQQ",       f"${L['QQQ']:.2f}",   f"{qqq_chg:+.2f}%")
    c3.metric("ATH 낙폭",  f"{dd:.1f}%",          sig['courage'][0])
    c4.metric("동파 모드",  sig['mode'],            f"주간RSI {sig['wrsi']:.1f}")
    c5.metric("QS 강도",   f"{sig['qs']:.2f}")
    c6.metric("σ₂ 피벗",  f"${sig['pvt']:.2f}")

    st.divider()

    # ── 과거 패턴 사전 계산 ───────────────────────────────────
    similar = find_similar_patterns(df, dd, dd_range=5.0)
    stats   = calc_stats(similar)

    # ── 탭 ───────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(["📈 현재 상황 & 신호", "🔍 과거 패턴 분석", "🤖 AI 조언"])

    # ═══════════════════════════════════════════════════
    # TAB 1: 현재 상황 & 신호
    # ═══════════════════════════════════════════════════
    with tab1:
        col_chart, col_signal = st.columns([3, 2])

        with col_chart:
            # ── 가격 + 피벗 차트 ──
            plot = df.tail(252).copy()

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=plot.index, y=plot['SOXL'],
                name='SOXL', line=dict(color='#60a5fa', width=2)
            ))
            fig.add_trace(go.Scatter(
                x=plot.index, y=plot['Pivot'],
                name='σ₂ 피벗', line=dict(color='#fbbf24', width=1, dash='dot'),
                opacity=0.7
            ))
            # 오늘 피벗 수평선
            fig.add_hline(
                y=sig['pvt'], line_color='#fbbf24', line_dash='dash', line_width=1,
                annotation_text=f"오늘 피벗 ${sig['pvt']:.2f}",
                annotation_position="top right",
                annotation_font_color='#fbbf24'
            )
            fig.update_layout(title='SOXL 최근 1년 + σ₂ 피벗', height=320, **CHART_LAYOUT)
            apply_grid(fig)
            st.plotly_chart(fig, use_container_width=True)

            # ── 낙폭 차트 ──
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=plot.index, y=plot['DD'],
                fill='tozeroy',
                line=dict(color='#f87171', width=1),
                fillcolor='rgba(248,113,113,0.25)',
                name='ATH 낙폭(%)'
            ))
            fig2.add_hline(
                y=dd, line_color='#fb923c', line_dash='dash',
                annotation_text=f"현재 {dd:.1f}%",
                annotation_font_color='#fb923c'
            )
            # 주요 낙폭 레벨 표시
            for level, label in [(-20, '-20%'), (-35, '-35%'), (-55, '-55%')]:
                if level >= plot['DD'].min():
                    fig2.add_hline(y=level, line_color='#475569', line_dash='dot',
                                   line_width=1, opacity=0.5)
            fig2.update_layout(title='ATH 대비 낙폭', height=180,
                                showlegend=False, **CHART_LAYOUT)
            apply_grid(fig2)
            st.plotly_chart(fig2, use_container_width=True)

        with col_signal:
            st.subheader("🎯 오늘의 전략 신호")

            # 동파법 신호 박스
            dp_color = "🟢" if sig['dongpa_buy'] else "⏳"
            st.info(f"""
**동파법 v8.0**

모드: **{sig['mode']}** (QQQ 주간 RSI {sig['wrsi']:.1f})
매수 기준: 오늘 **{sig['buy_thr']:.1f}%** 이하 하락
오늘 등락: **{sig['chg']:+.2f}%**
신호: {dp_color} {"**매수 조건 충족!**" if sig['dongpa_buy'] else "대기 중"}

QS 강도: {sig['qs']:.2f} — {sig['qs_label']}
유효 최대 슬롯: **{sig['eff_max']}개**
            """)

            # 시그마2 신호 박스
            s2_icon = "🟢" if sig['s2_action'] == 'BUY' else ("🔴" if sig['s2_action'] == 'SELL' else "⬜")
            st.info(f"""
**시그마2 전략**

시장 등급: **{sig['mkt']}**
QQQ vs 추세: **{sig['qvt']:+.1f}%**
오늘 피벗가: **${sig['pvt']:.2f}**
현재가: **${sig['price']:.2f}**
신호: {sig['s2_sig']}
            """)

            # 낙폭 단계 & 용기 레벨
            st.markdown("**📊 낙폭 단계별 행동 지침**")
            courage_color = {
                "🟢 평상시": "success",
                "🟡 경계 진입": "info",
                "🟠 매수 구간": "warning",
                "🔴 강한 매수": "error",
                "🚨 위기=기회": "error",
            }
            st.warning(f"""
**현재 낙폭 {dd:.1f}%**

{sig['courage'][0]}
→ {sig['courage'][1]}
            """)

            # 과거 패턴 요약 미리보기
            if stats:
                st.success(f"""
**과거 유사 패턴 ({stats['n']}건) 요약**

40일 후 평균: **{stats['r40_m']:+.1f}%**
양전 확률: **{stats['r40_p']:.0f}%**
            """)

        # ── 하락 시나리오 테이블 ──
        st.divider()
        st.subheader("📉 추가 하락 시나리오 — 역사가 말하는 것")
        st.caption("더 빠질수록 더 강한 기회였다는 것을, 데이터가 증명합니다.")

        scenario_df = build_scenario_table(df, sig['price'], dd)
        st.dataframe(
            scenario_df.style.map(
                lambda v: 'color: #22c55e; font-weight: bold' if isinstance(v, str) and v.startswith('+') else (
                    'color: #f87171' if isinstance(v, str) and v.startswith('-') and '%' in v and '낙폭' not in v else ''
                )
            ),
            use_container_width=True, hide_index=True
        )

    # ═══════════════════════════════════════════════════
    # TAB 2: 과거 패턴 분석
    # ═══════════════════════════════════════════════════
    with tab2:
        st.subheader(f"🔍 현재 낙폭 {dd:.1f}%와 유사한 역사적 구간 분석")

        dd_range = st.slider("유사 낙폭 허용 범위 (±%)", 2.0, 10.0, 5.0, 0.5,
                             help="범위를 넓힐수록 더 많은 사례가 포함됩니다")

        similar2 = find_similar_patterns(df, dd, dd_range)
        stats2   = calc_stats(similar2)

        if similar2.empty:
            st.warning(f"낙폭 {dd:.1f}% ± {dd_range:.0f}% 구간의 역사적 사례가 없습니다.")
        else:
            n = stats2['n']

            # 통계 지표
            st.markdown(f"**역사적으로 {n}번의 유사 구간이 있었습니다 (2018~현재)**")
            c1, c2, c3, c4 = st.columns(4)
            for col, fwd, label in [(c1, 5, '5일'), (c2, 10, '10일'), (c3, 20, '20일'), (c4, 40, '40일')]:
                m = stats2[f'r{fwd}_m']
                p = stats2[f'r{fwd}_p']
                col.metric(
                    f"{label} 후 평균",
                    f"{m:+.1f}%",
                    f"양전 확률 {p:.0f}%",
                    delta_color="normal" if m >= 0 else "inverse"
                )

            st.divider()

            # ── 경로 팬 차트 ──
            paths = get_paths(df, similar2['date'].tolist())

            fig3 = go.Figure()
            # 개별 경로
            for p in paths:
                fig3.add_trace(go.Scatter(
                    y=p, mode='lines',
                    line=dict(color='rgba(96,165,250,0.15)', width=1),
                    showlegend=False
                ))
            # 중앙값 / 평균 경로
            if paths:
                max_len = min(len(p) for p in paths)
                arr = np.array([p[:max_len] for p in paths])
                fig3.add_trace(go.Scatter(
                    y=np.median(arr, axis=0), mode='lines',
                    name='중앙값 경로',
                    line=dict(color='#4ade80', width=3)
                ))
                fig3.add_trace(go.Scatter(
                    y=np.mean(arr, axis=0), mode='lines',
                    name='평균 경로',
                    line=dict(color='#fbbf24', width=2, dash='dash')
                ))
                # 25~75 백분위 밴드
                low25  = np.percentile(arr, 25, axis=0)
                high75 = np.percentile(arr, 75, axis=0)
                x_vals = list(range(max_len))
                fig3.add_trace(go.Scatter(
                    x=x_vals + x_vals[::-1],
                    y=list(high75) + list(low25[::-1]),
                    fill='toself',
                    fillcolor='rgba(96,165,250,0.1)',
                    line=dict(color='rgba(0,0,0,0)'),
                    name='25~75% 구간',
                    showlegend=True
                ))

            fig3.add_hline(y=100, line_color='white', line_dash='dot', line_width=1)
            fig3.update_layout(
                title=f'낙폭 {dd:.1f}% ± {dd_range:.0f}% 이후 SOXL 경로 ({n}건) — 매수 시점 = 100',
                xaxis_title='이후 거래일',
                yaxis_title='매수 시점 = 100',
                height=420, **CHART_LAYOUT
            )
            apply_grid(fig3)
            st.plotly_chart(fig3, use_container_width=True)

            # ── 수익률 분포 히스토그램 ──
            c_h1, c_h2 = st.columns(2)

            def hist_chart(data, title, color):
                fig = go.Figure()
                fig.add_trace(go.Histogram(
                    x=data.dropna(), nbinsx=20,
                    marker_color=[color if v >= 0 else '#f87171' for v in data.dropna()],
                    name=title
                ))
                fig.add_vline(x=0, line_color='white', line_dash='dash', line_width=1)
                fig.update_layout(title=title, height=240, showlegend=False,
                                   xaxis_title='수익률(%)', **CHART_LAYOUT)
                apply_grid(fig)
                return fig

            c_h1.plotly_chart(hist_chart(similar2['r20'], '20일 후 수익률 분포', '#4ade80'),
                               use_container_width=True)
            c_h2.plotly_chart(hist_chart(similar2['r40'], '40일 후 수익률 분포', '#4ade80'),
                               use_container_width=True)

            # ── 상세 데이터 ──
            with st.expander(f"유사 패턴 상세 ({n}건)"):
                disp = similar2[['date', 'price', 'dd', 'mode', 'qs',
                                  'r5', 'r10', 'r20', 'r40']].copy()
                disp.columns = ['날짜', 'SOXL가', '낙폭%', '모드', 'QS',
                                  '5일%', '10일%', '20일%', '40일%']
                disp['날짜'] = disp['날짜'].dt.strftime('%Y-%m-%d')
                for c in ['낙폭%', '5일%', '10일%', '20일%', '40일%']:
                    disp[c] = disp[c].round(1)
                disp['QS'] = disp['QS'].round(2)
                st.dataframe(disp, use_container_width=True)

    # ═══════════════════════════════════════════════════
    # TAB 3: AI 조언
    # ═══════════════════════════════════════════════════
    with tab3:
        st.subheader("🤖 Claude AI 투자 코칭")

        if not api_key:
            st.warning("👈 사이드바에 Anthropic API 키를 입력하면 AI 조언을 받을 수 있습니다.")
            st.info("""
**API 키 없이도 사용 가능한 기능:**
- Tab 1: 실시간 전략 신호 확인 및 하락 시나리오 분석
- Tab 2: 과거 유사 패턴 통계 및 경로 시각화
            """)
        else:
            c_btn, c_opt = st.columns([1, 3])
            with c_btn:
                run_btn = st.button("🎯 AI 조언 받기", use_container_width=True, type="primary")
            with c_opt:
                focus = st.radio(
                    "조언 중점 선택",
                    ["종합 분석", "심리 코칭", "동파법 집중", "시그마2 집중"],
                    horizontal=True
                )

            st.divider()

            # 현재 상황 요약 (조언 전 항상 표시)
            col_s1, col_s2 = st.columns(2)
            with col_s1:
                st.markdown("**📊 현재 상황 요약**")
                st.markdown(f"""
- SOXL: **${sig['price']:.2f}** ({sig['chg']:+.2f}%)
- ATH 낙폭: **{dd:.1f}%** → {sig['courage'][0]}
- 동파법 모드: **{sig['mode']}** | 신호: {"**🟢 매수!**" if sig['dongpa_buy'] else "⏳ 대기"}
- 시그마2 신호: {sig['s2_sig']}
                """)
            with col_s2:
                if stats:
                    st.markdown("**📈 과거 패턴 통계 (±5%)**")
                    st.markdown(f"""
- 유사 사례: **{stats['n']}건**
- 20일 후 평균: **{stats['r20_m']:+.1f}%** (양전 {stats['r20_p']:.0f}%)
- 40일 후 평균: **{stats['r40_m']:+.1f}%** (양전 {stats['r40_p']:.0f}%)
                    """)

            if run_btn:
                with st.spinner("Claude가 데이터를 분석하고 있습니다..."):
                    advice_text = get_advice(api_key, sig, stats, focus)
                st.divider()
                st.markdown(advice_text)
                st.divider()
                st.caption(
                    f"⚠️ 위 조언은 참고용이며 투자 결정은 본인 책임입니다. "
                    f"생성 시각: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
                )

# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
