import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import ta

st.set_page_config(
    page_title="FX予測アプリ",
    page_icon="📈",
    layout="centered"
)

st.title("FX 予測＆利確・損切り")
st.caption("ドル円 / ポン円 / ゴールド ｜ 5分足・15分足")

# ==============================
# サイドバー設定
# ==============================
symbol_map = {
    "ドル円 (USD/JPY)": "USDJPY=X",
    "ポン円 (GBP/JPY)": "GBPJPY=X",
    "ゴールド (XAU/USD)": "GC=F"
}

symbol_name = st.sidebar.selectbox("通貨ペアを選択", list(symbol_map.keys()))
symbol = symbol_map[symbol_name]

interval = st.sidebar.selectbox("時間足を選択", ["5m", "15m"], format_func=lambda x: "5分足" if x == "5m" else "15分足")
atr_sl = st.sidebar.slider("損切り ATR倍率", 1.0, 2.5, 1.5, 0.1)
atr_tp = st.sidebar.slider("利確 ATR倍率", 1.5, 4.0, 2.5, 0.1)

# ==============================
# データ取得・特徴量
# ==============================
@st.cache_data(ttl=300)
def get_data(symbol, interval):
    df = yf.download(symbol, interval=interval, period="60d", progress=False)
    df = df.dropna()
    df.columns = [c.lower() for c in df.columns]
    return df

def make_features(df):
    df = df.copy()
    df["sma_10"] = ta.trend.sma_indicator(df["close"], window=10)
    df["sma_30"] = ta.trend.sma_indicator(df["close"], window=30)
    df["rsi"] = ta.momentum.rsi(df["close"], window=14)
    df["macd"] = ta.trend.macd_diff(df["close"])
    df["atr"] = ta.volatility.average_true_range(df["high"], df["low"], df["close"], window=14)
    
    for i in range(1, 6):
        df[f"return_{i}"] = df["close"].pct_change(i)
    
    df["target"] = (df["close"].shift(-3) > df["close"]).astype(int)
    df = df.dropna()
    return df

# ==============================
# モデル学習
# ==============================
@st.cache_resource
def train_model(df):
    feature_cols = [c for c in df.columns if c not in ["open", "high", "low", "close", "volume", "target", "atr"]]
    X = df[feature_cols]
    y = df["target"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    model = lgb.LGBMClassifier(
        n_estimators=150,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        verbose=-1
    )
    model.fit(X_train, y_train)
    return model, feature_cols

# ==============================
# メイン処理
# ==============================
if st.button("予測する", type="primary", use_container_width=True):
    with st.spinner("データ取得と学習をしています..."):
        df = get_data(symbol, interval)
        df = make_features(df)
        model, feature_cols = train_model(df)
        
        latest = df.iloc[[-1]]
        X_latest = latest[feature_cols]
        
        proba = model.predict_proba(X_latest)[0]
        pred = model.predict(X_latest)[0]
        
        direction = "買い" if pred == 1 else "売り"
        confidence = proba[pred]
        
        current_price = float(latest["close"].values[0])
        atr = float(latest["atr"].values[0])
        
        if direction == "買い":
            stop_loss = current_price - (atr * atr_sl)
            take_profit = current_price + (atr * atr_tp)
        else:
            stop_loss = current_price + (atr * atr_sl)
            take_profit = current_price - (atr * atr_tp)
    
    st.subheader("予測結果")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("方向", direction)
    col2.metric("信頼度", f"{confidence:.1%}")
    col3.metric("現在価格", f"{current_price:.3f}")
    
    st.divider()
    
    col4, col5 = st.columns(2)
    col4.metric("損切り (SL)", f"{stop_loss:.3f}")
    col5.metric("利確 (TP)", f"{take_profit:.3f}")
    
    st.caption(f"ATR: {atr:.5f} ｜ リスクリワード 1:{atr