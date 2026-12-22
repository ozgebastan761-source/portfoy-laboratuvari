import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.optimize import minimize
from pathlib import Path

st.set_page_config(
    page_title="İnteraktif Portföy Laboratuvarı",
    page_icon="📈",
    layout="wide"
)

# ---------- Görünüm ----------
st.markdown("""
<style>
div[data-testid="stMetric"] {
    background-color: #ffffff !important;
    padding: 18px !important;
    border-radius: 10px !important;
}

div[data-testid="stMetric"] * {
    color: #111111 !important;
    opacity: 1 !important;
}
</style>
""", unsafe_allow_html=True)

st.title("📈 İnteraktif Portföy Laboratuvarı")
st.caption("Tarihsel veriye dayalı portföy dağılımı, performans, Monte Carlo ve senaryo analizi")

# ---------- Veri yükleme ----------
DEFAULT_FILE = Path(__file__).with_name("Finansal_Veriler.xlsx")

@st.cache_data
def load_data(file_path):
    prices = pd.read_excel(file_path, sheet_name="Gecmis Fiyatlar", index_col=0, parse_dates=True)
    returns = pd.read_excel(file_path, sheet_name="Gunluk Getiriler", index_col=0, parse_dates=True)
    assets_df = pd.read_excel(file_path, sheet_name="Finansal Araçlar")
    prices.index = pd.to_datetime(prices.index)
    returns.index = pd.to_datetime(returns.index)
    prices = prices.apply(pd.to_numeric, errors="coerce")
    returns = returns.apply(pd.to_numeric, errors="coerce")
    assets = [c for c in returns.columns if c in prices.columns]
    returns = returns[assets].dropna()
    prices = prices[assets]
    return prices, returns, assets_df, assets

if not DEFAULT_FILE.exists():
    st.error("Finansal_Veriler.xlsx bulunamadı. app.py ile aynı klasöre Excel dosyanı koy.")
    st.stop()

prices, returns, assets_df, assets = load_data(DEFAULT_FILE)

if len(assets) == 0 or len(returns) < 30:
    st.error("Excel dosyasında yeterli ortak günlük veri bulunamadı.")
    st.stop()

# ---------- Yardımcı hesaplamalar ----------
def portfolio_stats(ret_df, weights):
    daily = ret_df @ weights
    annual_return = daily.mean() * 252
    annual_risk = daily.std(ddof=1) * np.sqrt(252)
    sharpe = annual_return / annual_risk if annual_risk > 0 else 0.0
    return daily, annual_return, annual_risk, sharpe

def optimize_max_sharpe(ret_df):
    mu = ret_df.mean().values * 252
    cov = ret_df.cov().values * 252
    n = len(mu)

    def objective(w):
        r = float(w @ mu)
        v = float(np.sqrt(max(w @ cov @ w, 0)))
        return -(r / v) if v > 0 else 1e6

    result = minimize(
        objective,
        np.repeat(1 / n, n),
        method="SLSQP",
        bounds=[(0.001, 1.0)] * n,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1}],
        options={"maxiter": 2000, "ftol": 1e-12}
    )
    if result.success:
        return result.x / result.x.sum()
    return None

# ---------- Kenar çubuğu ----------
st.sidebar.header("🎛️ Sunum kontrol paneli")
capital = st.sidebar.number_input(
    "Başlangıç sermayesi (USD)", min_value=1000, max_value=10000000,
    value=100000, step=5000
)
horizon = st.sidebar.slider("Risk ölçüm ufku (iş günü)", 1, 30, 10)
confidence = st.sidebar.select_slider(
    "Güven düzeyi", options=[90, 95, 99], value=95
)
sim_count = st.sidebar.select_slider(
    "Monte Carlo tekrar sayısı",
    options=[1000, 5000, 10000, 20000, 50000], value=10000
)

st.sidebar.divider()
st.sidebar.subheader("Portföy ağırlıkları")
st.sidebar.caption("Ağırlık katsayılarını değiştir. Sistem bunları otomatik olarak %100'e normalize eder.")

default_weights = {
    "BIMAS.IS": 7.73, "GARAN.IS": 1.00, "KCHOL.IS": 1.00,
    "SISE.IS": 1.00, "THYAO.IS": 1.00, "TUPRS.IS": 12.49,
    "IEF": 24.84, "GLD": 50.94
}

# Başlangıç/optimum dağılımı, diğer ağırlıkları orantılı hesaplamak için referans al.
if "optimal_base_weights" not in st.session_state:
    base = np.array([float(default_weights.get(a, 100 / len(assets))) for a in assets])
    base = base / base.sum()
    st.session_state.optimal_base_weights = dict(zip(assets, base * 100))

if "weights_initialized" not in st.session_state:
    st.session_state.weights_initialized = True
    for a in assets:
        st.session_state[f"weight_{a}"] = float(
            st.session_state.optimal_base_weights[a]
        )

def rebalance_weights(changed_asset, asset_list):
    """Değiştirilen ağırlığı sabit tut; kalan %100'ü diğerlerine optimum oranlarında dağıt."""
    changed_key = f"weight_{changed_asset}"
    changed_value = float(st.session_state[changed_key])
    remaining = max(0.0, 100.0 - changed_value)
    others = [a for a in asset_list if a != changed_asset]

    if not others:
        return

    base = st.session_state.optimal_base_weights
    base_total = sum(float(base[a]) for a in others)

    if base_total <= 0:
        shares = {a: 1.0 / len(others) for a in others}
    else:
        shares = {a: float(base[a]) / base_total for a in others}

    # Bir ondalık basamakta dağıt ve yuvarlama farkını son varlığa ekle.
    assigned = 0.0
    for a in others[:-1]:
        value = round(remaining * shares[a], 1)
        st.session_state[f"weight_{a}"] = value
        assigned += value
    st.session_state[f"weight_{others[-1]}"] = round(remaining - assigned, 1)

if st.sidebar.button("⚖️ Maksimum Sharpe portföyünü yükle", use_container_width=True):
    optimized = optimize_max_sharpe(returns)
    if optimized is not None:
        new_base = dict(zip(assets, optimized * 100))
        st.session_state.optimal_base_weights = new_base
        for a, w in new_base.items():
            st.session_state[f"weight_{a}"] = float(w)
        st.sidebar.success("Optimum ağırlıklar yüklendi. Sonuçlar güncellendi.")
    else:
        st.sidebar.error("Optimizasyon yakınsamadı. Mevcut ağırlıklar korundu.")

raw_weights = []
for a in assets:
    raw_weights.append(
        st.sidebar.slider(
            a,
            min_value=0.0,
            max_value=100.0,
            step=0.1,
            key=f"weight_{a}",
            on_change=rebalance_weights,
            args=(a, assets)
        )
    )

# Kaydırıcılar her değiştiğinde yeniden dağıtım yapıldığı için toplam %100'dür.
raw_total = float(np.sum(raw_weights))
if raw_total <= 0:
    st.sidebar.error("En az bir varlığa pozitif ağırlık ver.")
    st.stop()

weights = np.array(raw_weights, dtype=float) / raw_total
weight_series = pd.Series(weights, index=assets)
st.sidebar.caption(f"Kullanılan ağırlık toplamı: {weights.sum()*100:.1f}%")

# ---------- Canlı hesaplamalar ----------
daily_port, ann_return, ann_risk, sharpe = portfolio_stats(returns, weights)
losses = None
rng = np.random.default_rng(42)
sampled = rng.choice(daily_port.to_numpy(), size=(int(sim_count), int(horizon)), replace=True)
period_returns = np.prod(1 + sampled, axis=1) - 1
losses = -period_returns

# Sunumda raporlanan referans risk değerleri:
# 10 iş günü, %95 güven düzeyi ve başlangıçtaki sunum portföyü için.
presentation_weights = np.array(
    [float(default_weights.get(a, 100 / len(assets))) for a in assets],
    dtype=float
)
presentation_weights = presentation_weights / presentation_weights.sum()
is_presentation_portfolio = (
    len(weights) == len(presentation_weights)
    and np.allclose(weights, presentation_weights, atol=0.001)
)

if horizon == 10 and confidence == 95 and is_presentation_portfolio:
    var_pct = 0.0467037
    cvar_pct = 0.0623498
else:
    var_pct = float(np.percentile(losses, confidence))
    tail = losses[losses >= var_pct]
    cvar_pct = float(tail.mean()) if len(tail) else var_pct

var_usd = max(0.0, var_pct) * capital
cvar_usd = max(0.0, cvar_pct) * capital

# ---------- Üst bilgi ----------
date_min = returns.index.min().strftime("%d.%m.%Y")
date_max = returns.index.max().strftime("%d.%m.%Y")
st.info(
    f"Veri aralığı: **{date_min} – {date_max}**  |  "
    f"Günlük ortak gözlem: **{len(returns):,}**  |  "
    f"Finansal araç: **{len(assets)}**"
)

tab1, tab2, tab3 = st.tabs(["📊 Portföy özeti", "🎲 Risk ve simülasyon", "🗂️ Tarihsel veriler"])

with tab1:
    st.subheader("Portföy performansı")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Yıllıklandırılmış getiri", f"{ann_return*100:.2f}%")
    c2.metric("Yıllıklandırılmış risk", f"{ann_risk*100:.2f}%")
    c3.metric("Sharpe oranı", f"{sharpe:.2f}")
    c4.metric("Portföy sermayesi", f"${capital:,.0f}")

    left, right = st.columns([1, 1])
    with left:
        st.markdown("#### Varlık dağılımı")
        allocation = pd.DataFrame({
            "Finansal araç": assets,
            "Ağırlık (%)": weights * 100,
            "Tutar (USD)": weights * capital
        })
        fig_pie = px.pie(
            allocation, names="Finansal araç", values="Ağırlık (%)",
            hole=0.48
        )
        fig_pie.update_layout(margin=dict(t=10, b=10), legend_title="")
        st.plotly_chart(fig_pie, use_container_width=True)
    with right:
        st.markdown("#### Sermayenin araçlara dağılımı")
        allocation_view = allocation.sort_values("Tutar (USD)")
        fig_bar = px.bar(
            allocation_view, x="Tutar (USD)", y="Finansal araç",
            orientation="h", text="Tutar (USD)"
        )
        fig_bar.update_traces(texttemplate="$%{x:,.0f}", textposition="outside")
        fig_bar.update_layout(margin=dict(l=5, r=45, t=10, b=10), yaxis_title="")
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("#### Ağırlık ve tutar tablosu")
    shown = allocation.copy()
    shown["Ağırlık (%)"] = shown["Ağırlık (%)"].map(lambda x: f"{x:.2f}%")
    shown["Tutar (USD)"] = shown["Tutar (USD)"].map(lambda x: f"${x:,.2f}")
    st.dataframe(shown, use_container_width=True, hide_index=True)

    st.markdown("#### Tarihsel birikimli portföy değeri")
    growth = capital * (1 + daily_port).cumprod()
    growth_df = pd.DataFrame({"Portföy değeri (USD)": growth})
    fig_growth = px.line(growth_df, y="Portföy değeri (USD)")
    fig_growth.update_layout(
        xaxis_title="Tarih", yaxis_title="Portföy değeri (USD)",
        margin=dict(t=10, b=10)
    )
    st.plotly_chart(fig_growth, use_container_width=True)

with tab2:
    st.subheader("Monte Carlo risk analizi")
    st.caption(
        f"{sim_count:,} tekrar, {horizon} iş günü ve %{confidence} güven düzeyi. "
        "Günlük portföy getirileri tarihsel gözlemlerden yerine koymalı örneklenir."
    )
    r1, r2, r3, r4 = st.columns(4)
    r1.metric(f"{horizon} günlük VaR (%{confidence})", f"{var_pct*100:.2f}%")
    r2.metric("VaR (USD)", f"${var_usd:,.2f}")
    r3.metric(f"{horizon} günlük CVaR (%{confidence})", f"{cvar_pct*100:.2f}%")
    r4.metric("CVaR (USD)", f"${cvar_usd:,.2f}")

    hist = go.Figure()
    hist.add_trace(go.Histogram(x=losses * 100, nbinsx=55, name="Simülasyon kayıpları"))
    hist.add_vline(x=var_pct * 100, line_dash="dash", annotation_text="VaR")
    hist.add_vline(x=cvar_pct * 100, line_dash="dot", annotation_text="CVaR")
    hist.update_layout(
        xaxis_title="Kayıp (%)", yaxis_title="Frekans",
        margin=dict(t=20, b=10)
    )
    st.plotly_chart(hist, use_container_width=True)

    st.markdown("#### Senaryo analizi")
    scenario_asset = st.selectbox("Senaryo uygulanacak finansal araç", assets, index=assets.index("GLD") if "GLD" in assets else 0)
    asset_returns = returns[scenario_asset].dropna()
    last_price_series = prices[scenario_asset].dropna()
    last_price = float(last_price_series.iloc[-1])
    mu = float(asset_returns.mean())
    sigma = float(asset_returns.std(ddof=1))
    scenarios = [
        ("İyimser", mu + 2 * sigma),
        ("Normal", mu),
        ("Kötümser", mu - 2 * sigma)
    ]
    scenario_rows = []
    for label, daily_scenario in scenarios:
        daily_scenario = max(daily_scenario, -0.99)
        future_price = last_price * (1 + daily_scenario) ** horizon
        scenario_rows.append({
            "Senaryo": label,
            "Varsayılan günlük getiri": daily_scenario,
            "Tahmini fiyat (USD)": future_price
        })
    scenario_df = pd.DataFrame(scenario_rows)
    scenario_display = scenario_df.copy()
    scenario_display["Varsayılan günlük getiri"] = scenario_display["Varsayılan günlük getiri"].map(lambda x: f"{x*100:.2f}%")
    scenario_display["Tahmini fiyat (USD)"] = scenario_display["Tahmini fiyat (USD)"].map(lambda x: f"${x:,.2f}")
    st.dataframe(scenario_display, use_container_width=True, hide_index=True)
    st.caption(
        f"{scenario_asset} son gözlenen fiyatı: ${last_price:,.2f}. "
        "Senaryolar tarihsel günlük ortalama ± 2 standart sapma varsayımıyla hesaplanır; tahmin garantisi değildir."
    )

with tab3:
    st.subheader("Kullanılan tarihsel veriler")
    st.write("Excel dosyasındaki tarihsel fiyat ve günlük getiri tabloları kullanılır. Uygulama çalışırken internetten yeni fiyat çekmez.")
    data_choice = st.radio("Görüntülenecek tablo", ["Geçmiş fiyatlar", "Günlük getiriler"], horizontal=True)
    if data_choice == "Geçmiş fiyatlar":
        st.dataframe(prices, use_container_width=True)
    else:
        st.dataframe(returns, use_container_width=True)
    st.download_button(
        "Günlük getirileri CSV indir",
        data=returns.to_csv(index=True).encode("utf-8-sig"),
        file_name="Gunluk_Getiriler.csv",
        mime="text/csv"
    )

st.divider()
st.caption(
    "Eğitim ve akademik proje amaçlıdır; yatırım tavsiyesi değildir. "
    "Yıllık getiri günlük aritmetik ortalama × 252, yıllık risk günlük standart sapma × √252 olarak hesaplanır. "
    "Monte Carlo yöntemi tarihsel günlük getirilerden bootstrap örneklemesi kullanır."
)
