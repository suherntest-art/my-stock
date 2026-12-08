import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from FinMind.data import DataLoader
import lightgbm as lgb
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import plotly.express as px
import plotly.graph_objects as go

# ==========================================
# 網頁基本設定
# ==========================================
st.set_page_config(
    page_title="台股 AI 多空預測系統 (技術面 + 籌碼面)",
    page_icon="📈",
    layout="wide"
)

st.title("📈 台股 AI 多空預測專題儀表板")
st.markdown("結合 **Yahoo Finance 技術指標** 與 **FinMind 三大法人籌碼**，透過機器學習預測未來股價趨勢。")

# ==========================================
# 快取台股基本資料表 (用來自動判斷上市/上櫃與顯示中文名稱)
# ==========================================
@st.cache_data(ttl=86400)
def get_tw_stock_info():
    dl = DataLoader()
    info_df = dl.taiwan_stock_info()
    info_df = info_df.drop_duplicates(subset=['stock_id'], keep='last')
    return info_df.set_index('stock_id')[['stock_name', 'type']].to_dict('index')

stock_info_dict = get_tw_stock_info()

def resolve_ticker(user_input):
    """將使用者輸入（如 2371 或 2371.tw）標準化為 (完整代號, 股票中文名稱, 市場別)"""
    clean_id = user_input.strip().upper().split(".")[0]
    info = stock_info_dict.get(clean_id)
    
    if info:
        name = info['stock_name']
        suffix = ".TWO" if info['type'] == 'tpex' else ".TW"
        market = "上櫃" if info['type'] == 'tpex' else "上市"
        return f"{clean_id}{suffix}", name, market
    else:
        return f"{clean_id}.TW", "未知名稱", "預設上市"

# ==========================================
# 側邊欄：參數設定區
# ==========================================
st.sidebar.header("⚙️ 模型與參數設定")
raw_input = st.sidebar.text_input("輸入台股代碼 (直接輸入數字即可)", value="2371")
ticker_symbol, stock_name, market_type = resolve_ticker(raw_input)

st.sidebar.caption(f"✅ 已自動辨識：**{stock_name} ({ticker_symbol})**｜{market_type}")

period = st.sidebar.selectbox(
    "歷史資料區間",
    options=[f"{i}y" for i in range(1, 11)],
    index=4,
    format_func=lambda x: f"{x.replace('y', '')} 年"
)
future_days = st.sidebar.slider("預測未來幾天表現 (交易日)", min_value=1, max_value=20, value=5)
threshold = st.sidebar.slider("漲跌幅定義門檻 (%)", min_value=1.0, max_value=10.0, value=3.0, step=0.5) / 100
split_ratio = st.sidebar.slider("訓練集比例", min_value=0.6, max_value=0.9, value=0.8, step=0.05)

model_choice = st.sidebar.selectbox(
    "選擇預測模型",
    options=["LightGBM", "XGBoost", "Random Forest (隨機森林)"]
)

use_balanced = st.sidebar.checkbox(
    "啟用類別平衡 (Class Weight Balanced)",
    value=True,
    help="提高少數類別（大漲/大跌）的訓練權重，避免模型因為平盤天數較多而全部預測成平盤。"
)

min_confidence = st.sidebar.slider(
    "買進最低信心機率門檻 (%)",
    min_value=30, max_value=70, value=45, step=5,
    help="全域套用至「今日最新預測」與「歷史回測」：看漲機率須達此門檻才觸發看漲訊號。"
) / 100

st.sidebar.markdown("---")
st.sidebar.info("💡 提示：調整左側參數後，右側今日預測、圖表與回測結果會同步重新計算。")

# ==========================================
# 資料抓取與特徵工程
# ==========================================
@st.cache_data(ttl=3600)
def load_and_process_data(ticker, period_str, f_days, thresh):
    stock = yf.Ticker(ticker)
    df = stock.history(period=period_str)
    
    # 防呆機制：若預設 .TW 抓不到，自動改試 .TWO
    if df.empty and ticker.endswith(".TW"):
        alt_ticker = ticker.replace(".TW", ".TWO")
        df = yf.Ticker(alt_ticker).history(period=period_str)
        if not df.empty:
            ticker = alt_ticker

    if df.empty:
        return None
    df.index = df.index.tz_localize(None)

    # 抓取 FinMind 三大法人籌碼
    stock_id = ticker.split(".")[0]
    start_date = df.index[0].strftime('%Y-%m-%d')
    dl = DataLoader()
    inst_df = dl.taiwan_stock_institutional_investors(stock_id=stock_id, start_date=start_date)

    if not inst_df.empty:
        inst_df['net_buy'] = inst_df['buy'] - inst_df['sell']
        inst_pivot = inst_df.pivot_table(index='date', columns='name', values='net_buy', aggfunc='sum').fillna(0)
        inst_pivot.index = pd.to_datetime(inst_pivot.index).tz_localize(None)
        df['Foreign_Net'] = inst_pivot.get('Foreign_Investor', 0)
        df['Trust_Net'] = inst_pivot.get('Investment_Trust', 0)
        df['Dealer_Net'] = inst_pivot.get('Dealer_self', 0) + inst_pivot.get('Dealer_Hedging', 0)
    else:
        df['Foreign_Net'] = 0
        df['Trust_Net'] = 0
        df['Dealer_Net'] = 0

    df[['Foreign_Net', 'Trust_Net', 'Dealer_Net']] = df[['Foreign_Net', 'Trust_Net', 'Dealer_Net']].fillna(0)

    # 特徵工程：技術指標
    df['Return_5d'] = df['Close'].pct_change(5)
    df['Return_20d'] = df['Close'].pct_change(20)
    ma5 = df['Close'].rolling(window=5).mean()
    ma20 = df['Close'].rolling(window=20).mean()
    ma60 = df['Close'].rolling(window=60).mean()
    df['BIAS_5'] = (df['Close'] - ma5) / ma5
    df['BIAS_20'] = (df['Close'] - ma20) / ma20
    df['BIAS_60'] = (df['Close'] - ma60) / ma60

    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI_14'] = 100 - (100 / (1 + rs))

    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    macd = dif.ewm(span=9, adjust=False).mean()
    df['MACD_Hist'] = dif - macd

    df['Vol_Ratio'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
    df['Volatility_20d'] = df['Close'].pct_change().rolling(window=20).std()

    # 特徵工程：法人籌碼集中度
    df['Foreign_Ratio_1d'] = df['Foreign_Net'] / (df['Volume'] + 1)
    df['Foreign_Ratio_5d'] = df['Foreign_Net'].rolling(5).sum() / (df['Volume'].rolling(5).sum() + 1)
    df['Trust_Ratio_5d'] = df['Trust_Net'].rolling(5).sum() / (df['Volume'].rolling(5).sum() + 1)
    total_inst_net = df['Foreign_Net'] + df['Trust_Net'] + df['Dealer_Net']
    df['Total_Inst_Ratio_5d'] = total_inst_net.rolling(5).sum() / (df['Volume'].rolling(5).sum() + 1)

    # 定義預測目標 (0=上漲, 1=平盤, 2=下跌)
    df['Future_Return'] = df['Close'].shift(-f_days) / df['Close'] - 1
    conditions = [
        df['Future_Return'] > thresh,
        df['Future_Return'] < -thresh
    ]
    choices = [0, 2]
    df['Target'] = np.select(conditions, choices, default=1)

    return df

with st.spinner(f"正在抓取 {stock_name} ({ticker_symbol}) 股價與三大法人數據，請稍候..."):
    df = load_and_process_data(ticker_symbol, period, future_days, threshold)

if df is None:
    st.error(f"❌ 找不到「{raw_input}」的歷史股價資料，請確認股票代碼是否正確（例如：2330、2371、8069）。")
    st.stop()

# ==========================================
# 模型訓練與預測
# ==========================================
features = [
    'Return_5d', 'Return_20d', 'BIAS_5', 'BIAS_20', 'BIAS_60',
    'RSI_14', 'MACD_Hist', 'Vol_Ratio', 'Volatility_20d',
    'Foreign_Ratio_1d', 'Foreign_Ratio_5d', 'Trust_Ratio_5d', 'Total_Inst_Ratio_5d'
]

df_clean = df.dropna().copy()

if len(df_clean) < 50:
    st.warning(f"⚠️ **{stock_name} ({ticker_symbol})** 的有效歷史交易資料僅有 **{len(df_clean)} 筆**（可能為近期新掛牌股票），不足以計算季線與訓練機器學習模型。請改選掛牌滿 1 年以上的股票！")
    st.stop()

X = df_clean[features]
y = df_clean['Target']

split_idx = int(len(df_clean) * split_ratio)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
test_dates = df_clean.index[split_idx:]
test_prices = df_clean['Close'].iloc[split_idx:]

if y_train.nunique() < 3:
    st.warning(f"⚠️ 在目前的漲跌幅門檻（**±{threshold*100:.1f}%**）下，**{stock_name} ({ticker_symbol})** 的訓練集缺乏部分漲跌類別（僅出現 {y_train.nunique()} 種類別），無法進行三分類訓練。請調低「漲跌幅定義門檻」或拉長「歷史資料區間」！")
    st.stop()

cw_setting = "balanced" if use_balanced else None

if model_choice == "LightGBM":
    model = lgb.LGBMClassifier(
        n_estimators=70, learning_rate=0.05, max_depth=3,
        class_weight=cw_setting, random_state=42, verbose=-1
    )
    model.fit(X_train, y_train)
elif model_choice == "XGBoost":
    model = XGBClassifier(
        n_estimators=70, learning_rate=0.05, max_depth=3,
        random_state=42, eval_metric='mlogloss'
    )
    if use_balanced:
        sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
        model.fit(X_train, y_train, sample_weight=sample_weights)
    else:
        model.fit(X_train, y_train)
else:
    model = RandomForestClassifier(
        n_estimators=100, max_depth=5,
        class_weight=cw_setting, random_state=42
    )
    model.fit(X_train, y_train)

y_pred_raw = model.predict(X_test)
y_test_probs = model.predict_proba(X_test)
prob_up_idx = list(model.classes_).index(0) if 0 in model.classes_ else 0
test_up_probs = y_test_probs[:, prob_up_idx]

# 套用全域信心門檻：若原本預測看漲(0)，但看漲機率未達門檻，則轉為平盤觀望(1)
y_pred = np.where((y_pred_raw == 0) & (test_up_probs < min_confidence), 1, y_pred_raw)
acc = accuracy_score(y_test, y_pred)

# 最新交易日預測（同步套用全域信心門檻）
latest_data = df[features].iloc[[-1]]
latest_date = latest_data.index[0].strftime('%Y/%m/%d')
raw_future_pred = model.predict(latest_data)[0]
probs = model.predict_proba(latest_data)[0]
prob_dict = dict(zip(model.classes_, probs))
latest_up_prob = prob_dict.get(0, 0)

is_filtered_out = (raw_future_pred == 0) and (latest_up_prob < min_confidence)
future_pred = 1 if is_filtered_out else raw_future_pred

# ==========================================
# 區塊 1：最新交易日 AI 預測結果儀表板
# ==========================================
st.header(f"🎯 {stock_name} ({ticker_symbol}) 最新交易日預測結果（基準日：{latest_date}）")

col1, col2, col3, col4 = st.columns(4)
if future_pred == 0:
    pred_label = "📈 看漲 (0)"
elif future_pred == 2:
    pred_label = "📉 看跌 (2)"
elif is_filtered_out:
    pred_label = "➖ 觀望 (信心不足)"
else:
    pred_label = "➖ 平盤 (1)"

balance_tag = "｜已啟用平衡" if use_balanced else "｜未平衡"
col1.metric(f"模型判斷 ({model_choice}{balance_tag})", pred_label, f"買進門檻 ≥ {min_confidence:.0%}")
col2.metric("看漲機率 (>門檻)", f"{latest_up_prob:.1%}")
col3.metric("平盤機率 (區間內)", f"{prob_dict.get(1, 0):.1%}")
col4.metric("看跌機率 (<-門檻)", f"{prob_dict.get(2, 0):.1%}")

if future_pred == 0:
    st.success(f"💡 **解讀**：模型看多，且看漲機率（**{latest_up_prob:.1%}**）已達設定門檻（**{min_confidence:.0%}**），預期 {stock_name} ({ticker_symbol}) 未來 {future_days} 個交易日有較高機率上漲超過 {threshold*100:.1f}%。")
elif future_pred == 2:
    st.error(f"💡 **解讀**：模型看空，預期 {stock_name} ({ticker_symbol}) 未來 {future_days} 個交易日有較高機率下跌超過 {threshold*100:.1f}%，建議避開或偏空操作。")
elif is_filtered_out:
    st.warning(f"💡 **解讀**：模型雖傾向看漲，但看漲機率（**{latest_up_prob:.1%}**）低於左側設定的信心門檻（**{min_confidence:.0%}**），系統自動過濾為「觀望」，建議等待更明確訊號。")
else:
    st.info(f"💡 **解讀**：模型看平盤，預期 {stock_name} ({ticker_symbol}) 未來 {future_days} 個交易日股價將在 -{threshold*100:.1f}% 至 +{threshold*100:.1f}% 之間震盪整理。")

st.markdown("---")

# ==========================================
# 分頁設計：讓報告展示更有條理
# ==========================================
tab1, tab2, tab3 = st.tabs([
    "📊 一、資料探索與切分 (EDA)",
    "🧠 二、模型評估與特徵重要性",
    "💹 三、實務買賣訊號回測"
])

# --- 分頁 1：資料探索 ---
with tab1:
    st.subheader("1. 歷史股價走勢與時間序列切分點")
    split_date = df_clean.index[split_idx]
    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(
        x=df_clean.index[:split_idx],
        y=df_clean['Close'].iloc[:split_idx],
        mode='lines',
        name='訓練集 (Train)',
        line=dict(color='#1f77b4')
    ))
    fig_price.add_trace(go.Scatter(
        x=df_clean.index[split_idx:],
        y=df_clean['Close'].iloc[split_idx:],
        mode='lines',
        name='測試集 (Test)',
        line=dict(color='#ff7f0e')
    ))
    fig_price.add_vline(x=split_date, line_width=2, line_dash="dash", line_color="red")
    fig_price.update_layout(
        title=f"{stock_name} ({ticker_symbol}) 收盤價走勢與訓練/測試集切分（切分日：{split_date.strftime('%Y/%m/%d')}）",
        xaxis_title="日期",
        yaxis_title="收盤價 (元)",
        hovermode="x unified",
        xaxis_hoverformat="%Y/%m/%d",
        xaxis_tickformat="%Y/%m/%d"
    )
    st.plotly_chart(fig_price, use_container_width=True)

    col_eda1, col_eda2 = st.columns([1, 1.3])

    with col_eda1:
        st.subheader("2. 預測目標類別分佈")
        target_counts = df_clean['Target'].value_counts().reindex([0, 1, 2], fill_value=0)
        target_df = pd.DataFrame({
            '類別': ['上漲 (0)', '平盤 (1)', '下跌 (2)'],
            '交易日天數': target_counts.values
        })
        fig_target = px.bar(
            target_df, x='類別', y='交易日天數', color='類別',
            color_discrete_map={'上漲 (0)': '#d62728', '平盤 (1)': '#7f7f7f', '下跌 (2)': '#2ca02c'},
            text_auto=True, title="各類別樣本數統計 (檢視類別不平衡)"
        )
        st.plotly_chart(fig_target, use_container_width=True)

    with col_eda2:
        st.subheader("3. 特徵與未來報酬率相關性熱力圖")
        corr_cols = features + ['Future_Return']
        corr_matrix = df_clean[corr_cols].corr()

        fig_corr = px.imshow(
            corr_matrix, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title="13 項特徵 vs 未來報酬率 (Future_Return) 相關係數矩陣"
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    st.subheader("4. 13 項特徵指標定義彙整表")
    feature_desc = pd.DataFrame([
        {"類別": "技術面", "特徵名稱": "Return_5d / Return_20d", "計算邏輯簡述": "過去 5 日 / 20 日收盤價漲跌幅", "金融意義": "衡量短中期價格動能"},
        {"類別": "技術面", "特徵名稱": "BIAS_5 / BIAS_20 / BIAS_60", "計算邏輯簡述": "收盤價與 5/20/60 日均線乖離率", "金融意義": "判斷短期或波段是否超買/超賣"},
        {"類別": "技術面", "特徵名稱": "RSI_14", "計算邏輯簡述": "14 日相對強弱指標 (0~100)", "金融意義": "衡量買賣雙方力道強弱"},
        {"類別": "技術面", "特徵名稱": "MACD_Hist", "計算邏輯簡述": "MACD 快線 (DIF) 減慢線 (DEM)", "金融意義": "觀察多空趨勢與動能轉折"},
        {"類別": "技術面", "特徵名稱": "Vol_Ratio / Volatility_20d", "計算邏輯簡述": "當日量比 20 日均量 / 20 日報酬標準差", "金融意義": "辨識爆量攻擊與股價波動劇烈度"},
        {"類別": "籌碼面", "特徵名稱": "Foreign_Ratio_1d / 5d", "計算邏輯簡述": "外資 1 日 / 5 日淨買賣超佔成交量比", "金融意義": "觀察外資短線與波段佈局力道"},
        {"類別": "籌碼面", "特徵名稱": "Trust_Ratio_5d", "計算邏輯簡述": "投信近 5 日淨買賣超佔成交量比", "金融意義": "觀察內資投信季底作帳或波段買盤"},
        {"類別": "籌碼面", "特徵名稱": "Total_Inst_Ratio_5d", "計算邏輯簡述": "三大法人合計近 5 日買賣超佔比", "金融意義": "掌握整體機構法人合力方向"}
    ])
    st.dataframe(feature_desc, use_container_width=True, hide_index=True)

# --- 分頁 2：模型評估 ---
with tab2:
    st.subheader(f"測試集整體準確率 (Accuracy)：{acc:.2%}（已套用買進信心門檻 ≥ {min_confidence:.0%}）")

    col_eval1, col_eval2 = st.columns(2)

    with col_eval1:
        st.markdown("#### 1. 特徵重要性排名 (技術面 vs 籌碼面)")
        imp_df = pd.DataFrame({
            'Feature': features,
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=True)
        imp_df['類型'] = imp_df['Feature'].apply(lambda x: '法人籌碼指標' if 'Ratio' in x else '技術面指標')

        fig_imp = px.bar(
            imp_df, x='Importance', y='Feature', orientation='h', color='類型',
            color_discrete_map={'法人籌碼指標': '#ff7f0e', '技術面指標': '#1f77b4'},
            title=f"{model_choice} 特徵重要性分數"
        )
        st.plotly_chart(fig_imp, use_container_width=True)

    with col_eval2:
        st.markdown("#### 2. 測試集混淆矩陣 (Confusion Matrix)")
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        labels_name = ['上漲 (0)', '平盤 (1)', '下跌 (2)']
        fig_cm = px.imshow(
            cm, x=labels_name, y=labels_name, text_auto=True, color_continuous_scale="Blues",
            labels=dict(x="模型預測類別", y="真實漲跌類別", color="次數"),
            title="預測結果 vs 真實結果對照"
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("#### 3. 詳細分類評估報告 (Classification Report)")
    report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    report_df = pd.DataFrame(report_dict).transpose()
    report_df = report_df[['precision', 'recall', 'f1-score', 'support']].rename(
        index={
            '0': '上漲 (0)',
            '1': '平盤 (1)',
            '2': '下跌 (2)',
            'accuracy': '整體準確率 (Accuracy)',
            'macro avg': '宏觀平均 (Macro Avg)',
            'weighted avg': '加權平均 (Weighted Avg)'
        },
        columns={
            'precision': '精確率 (Precision)',
            'recall': '召回率 (Recall)',
            'f1-score': '綜合指標 (F1-score)',
            'support': '樣本天數 (Support)'
        }
    )
    st.dataframe(
        report_df.style.format({
            '精確率 (Precision)': '{:.3f}',
            '召回率 (Recall)': '{:.3f}',
            '綜合指標 (F1-score)': '{:.3f}',
            '樣本天數 (Support)': '{:.0f}'
        }),
        use_container_width=True
    )

# --- 分頁 3：實務買賣訊號與回測績效 ---
with tab3:
    st.subheader("1. 測試集期間：股價走勢與 AI 預測訊號標記")
    st.markdown(f"紅色向上三角形 `▲` 代表模型預測**看漲 (0) 且信心機率 ≥ {min_confidence:.0%}**，綠色向下三角形 `▼` 代表模型預測**看跌 (2)**。")

    test_future_ret = df_clean['Future_Return'].iloc[split_idx:].values

    eval_df = pd.DataFrame({
        'Date': test_dates,
        'Close': test_prices.values,
        'Pred': y_pred,
        'Prob_Up': test_up_probs,
        'Actual': y_test.values,
        'Future_Ret': test_future_ret
    })

    buy_signals = eval_df[eval_df['Pred'] == 0]
    sell_signals = eval_df[eval_df['Pred'] == 2]

    fig_sig = go.Figure()
    fig_sig.add_trace(go.Scatter(
        x=eval_df['Date'], y=eval_df['Close'], mode='lines', name='收盤價',
        line=dict(color='#333333', width=1.5)
    ))
    fig_sig.add_trace(go.Scatter(
        x=buy_signals['Date'], y=buy_signals['Close'], mode='markers', name=f'AI 看漲 (信心≥{min_confidence:.0%})',
        marker=dict(symbol='triangle-up', size=11, color='#d62728')
    ))
    fig_sig.add_trace(go.Scatter(
        x=sell_signals['Date'], y=sell_signals['Close'], mode='markers', name='AI 預測看跌 (2)',
        marker=dict(symbol='triangle-down', size=11, color='#2ca02c')
    ))

    fig_sig.update_layout(
        title=f"{stock_name} ({ticker_symbol}) 測試集買賣訊號分佈圖",
        xaxis_title="日期",
        yaxis_title="收盤價 (元)",
        hovermode="x unified",
        xaxis_hoverformat="%Y/%m/%d",
        xaxis_tickformat="%Y/%m/%d"
    )
    st.plotly_chart(fig_sig, use_container_width=True)

    st.markdown("---")

    # ==========================================
    # 模擬跟單累積報酬率曲線 (回測績效圖)
    # ==========================================
    st.subheader("2. 模擬跟單回測：AI 策略 vs 買進持有 (Buy & Hold)")

    include_fee = st.checkbox(
        "計入台股真實交易成本（買進手續費 0.1425%、賣出手續費 0.1425% + 證交稅 0.3%）",
        value=True
    )

    eval_df['Daily_Ret'] = eval_df['Close'].pct_change().fillna(0)

    # 交易邏輯：收到有效看漲訊號 (Pred == 0) 後「隔日」進場，持有 future_days 天
    eval_df['Position'] = (
        (eval_df['Pred'] == 0)
        .rolling(window=future_days, min_periods=1)
        .max()
        .shift(1)
        .fillna(0)
    )

    eval_df['Trade'] = eval_df['Position'].diff().fillna(0)
    if include_fee:
        eval_df['Cost'] = np.where(
            eval_df['Trade'] == 1, 0.001425,
            np.where(eval_df['Trade'] == -1, 0.004425, 0.0)
        )
    else:
        eval_df['Cost'] = 0.0

    eval_df['Strategy_Daily_Ret'] = eval_df['Position'] * eval_df['Daily_Ret'] - eval_df['Cost']
    eval_df['Cum_Strategy'] = ((1 + eval_df['Strategy_Daily_Ret']).cumprod() - 1) * 100
    eval_df['Cum_BuyHold'] = ((1 + eval_df['Daily_Ret']).cumprod() - 1) * 100

    final_strat_ret = eval_df['Cum_Strategy'].iloc[-1]
    final_bh_ret = eval_df['Cum_BuyHold'].iloc[-1]
    alpha_ret = final_strat_ret - final_bh_ret

    buy_count = len(buy_signals)
    win_rate = (buy_signals['Future_Ret'] > 0).mean() * 100 if buy_count > 0 else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("AI 策略累積報酬率", f"{final_strat_ret:.2f}%", f"{alpha_ret:+.2f}% (相較買進持有)")
    m2.metric("買進持有 (Buy & Hold)", f"{final_bh_ret:.2f}%")
    m3.metric("有效看漲訊號次數", f"{buy_count} 次")
    m4.metric(f"看漲後 {future_days} 日實際上漲勝率", f"{win_rate:.1f}%")

    fig_bt = go.Figure()
    fig_bt.add_trace(go.Scatter(
        x=eval_df['Date'], y=eval_df['Cum_Strategy'], mode='lines',
        name='AI 訊號跟單策略', line=dict(color='#d62728', width=2.5)
    ))
    fig_bt.add_trace(go.Scatter(
        x=eval_df['Date'], y=eval_df['Cum_BuyHold'], mode='lines',
        name='買進持有 (Buy & Hold)', line=dict(color='#7f7f7f', width=1.8, dash='dash')
    ))
    fig_bt.add_hline(y=0, line_width=1, line_color="black", opacity=0.3)

    fig_bt.update_layout(
        title=f"{stock_name} ({ticker_symbol}) 測試集累積報酬率曲線對照 (%)",
        xaxis_title="日期",
        yaxis_title="累積報酬率 (%)",
        hovermode="x unified",
        xaxis_hoverformat="%Y/%m/%d",
        xaxis_tickformat="%Y/%m/%d"
    )
    st.plotly_chart(fig_bt, use_container_width=True)
