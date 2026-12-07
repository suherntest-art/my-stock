# 匯入抓取 Yahoo Finance 股市數據的套件，並簡稱為 yf
import yfinance as yf
# 匯入處理表格數據（類似 Excel）的核心套件，並簡稱為 pd
import pandas as pd
# 匯入數學運算套件，並簡稱為 np
import numpy as np
# 匯入台灣金融開源資料庫套件 FinMind（用來抓三大法人籌碼）
from FinMind.data import DataLoader
# 匯入微軟開發的 LightGBM 機器學習模型套件，並簡稱為 lgb
import lightgbm as lgb
# 從機器學習評估工具中，匯入「計算準確率」與「詳細分類報告」的函式
from sklearn.metrics import accuracy_score, classification_report

# 匯入繪圖核心套件 matplotlib 與進階統計繪圖套件 seaborn
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 步驟 1：抓取歷史股價數據 (以大同 2371.TW 為例)
# ==========================================
# 設定要查詢的股票代號（台股上市股票需加上 .TW，上櫃則是 .TWO）
ticker_symbol = "2371.TW"
# 建立這檔股票的查詢物件，準備向 Yahoo Finance 要資料
stock = yf.Ticker(ticker_symbol)

# 抓取這檔股票過去 5 年（5y）的每日開盤價、最高價、最低價、收盤價與成交量，存成表格 df
df = stock.history(period="5y")

# ==========================================
# 步驟 1-2：【新增】串接 FinMind 抓取「三大法人買賣超」並合併
# ==========================================
# 取出純數字股票代號（把 "2371.TW" 變成 "2371"，因為 FinMind 不需要 .TW）
stock_id = ticker_symbol.split(".")[0]
# 取得股價表格 df 最早那一天的日期字串，作為 FinMind 抓取籌碼的起始日
start_date = df.index[0].strftime('%Y-%m-%d')

# 初始化 FinMind 資料下載器（若有免費註冊取得 token，可填入 DataLoader(token="你的token")）
dl = DataLoader()
# 向 FinMind 抓取三大法人每日買賣超明細（包含外資、投信、自營商）
inst_df = dl.taiwan_stock_institutional_investors(stock_id=stock_id, start_date=start_date)

# 計算每個法人每天的「淨買賣超股數」＝ 買進股數（buy）減去 賣出股數（sell）
inst_df['net_buy'] = inst_df['buy'] - inst_df['sell']

# 使用透視表（pivot），把原本直向排列的不同法人，轉成橫向獨立欄位，以日期（date）為索引
inst_pivot = inst_df.pivot_table(index='date', columns='name', values='net_buy', aggfunc='sum').fillna(0)

# 將 FinMind 的文字日期轉成標準時間格式，並移除時區設定，確保能跟 Yahoo Finance 的日期完美對齊
inst_pivot.index = pd.to_datetime(inst_pivot.index).tz_localize(None)
df.index = df.index.tz_localize(None)

# 取出「外資」、「投信」、「自營商（自行買賣＋避險）」每日淨買賣超股數，對齊合併進 df 表格
df['Foreign_Net'] = inst_pivot.get('Foreign_Investor', 0)
df['Trust_Net'] = inst_pivot.get('Investment_Trust', 0)
df['Dealer_Net'] = inst_pivot.get('Dealer_self', 0) + inst_pivot.get('Dealer_Hedging', 0)

# 若今天盤中或剛收盤 FinMind 尚未更新當天法人數據，先用 0 填補空值避免程式報錯
df[['Foreign_Net', 'Trust_Net', 'Dealer_Net']] = df[['Foreign_Net', 'Trust_Net', 'Dealer_Net']].fillna(0)

# ==========================================
# 步驟 2：特徵工程 (把原始價格與籌碼算成指標)
# ==========================================
# --- A. 原本的 9 個技術指標 ---
# 計算「過去 5 個交易日」的收盤價漲跌幅（動能因子），存進新欄位 Return_5d
df['Return_5d'] = df['Close'].pct_change(5)
# 計算「過去 20 個交易日（約一個月）」的收盤價漲跌幅，存進新欄位 Return_20d
df['Return_20d'] = df['Close'].pct_change(20)

# 計算 5 日移動平均線（週線）：把過去 5 天的收盤價取平均值
ma5 = df['Close'].rolling(window=5).mean()
# 計算 20 日移動平均線（月線）：把過去 20 天的收盤價取平均值
ma20 = df['Close'].rolling(window=20).mean()
# 計算 60 日移動平均線（季線）：把過去 60 天的收盤價取平均值
ma60 = df['Close'].rolling(window=60).mean()

# 計算 5 日均線乖離率：(今日收盤價 - 週線) ÷ 週線，衡量短期是否漲太多或跌太深
df['BIAS_5'] = (df['Close'] - ma5) / ma5
# 計算 20 日均線乖離率：(今日收盤價 - 月線) ÷ 月線
df['BIAS_20'] = (df['Close'] - ma20) / ma20
# 計算 60 日均線乖離率：(今日收盤價 - 季線) ÷ 季線
df['BIAS_60'] = (df['Close'] - ma60) / ma60

# 計算每天收盤價與昨天的價差（今天漲幾元或跌幾元）
delta = df['Close'].diff()
# 抓出「上漲」的日子（跌的日子算 0 元），並計算過去 14 天的平均上漲金額
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
# 抓出「下跌」的日子並轉成正數（漲的日子算 0 元），計算過去 14 天的平均下跌金額
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
# 計算相對強弱值 RS = 平均漲幅 ÷ 平均跌幅
rs = gain / loss
# 套用標準公式，將 RS 轉換成介於 0 到 100 之間的「14 日 RSI 指標」
df['RSI_14'] = 100 - (100 / (1 + rs))

# 計算 12 日指數移動平均線（EMA12，對近期價格給予較高權重）
ema12 = df['Close'].ewm(span=12, adjust=False).mean()
# 計算 26 日指數移動平均線（EMA26）
ema26 = df['Close'].ewm(span=26, adjust=False).mean()
# 計算 MACD 的快線（DIF = 12日EMA - 26日EMA）
dif = ema12 - ema26
# 計算 MACD 的慢線（將快線再取 9 日指數移動平均）
macd = dif.ewm(span=9, adjust=False).mean()
# 計算 MACD 柱狀體（快線減慢線，用來觀察多空力道消長）
df['MACD_Hist'] = dif - macd

# 計算成交量比：今日成交量 ÷ 過去 20 日平均成交量（大於 1 代表爆量，小於 1 代表量縮）
df['Vol_Ratio'] = df['Volume'] / df['Volume'].rolling(window=20).mean()
# 計算 20 日歷史波動率：過去 20 天每日漲跌幅的標準差（數字越大代表股價跳動越劇烈）
df['Volatility_20d'] = df['Close'].pct_change().rolling(window=20).std()

# --- B. 【新增】4 個三大法人籌碼集中度指標（除以成交股數，避免爆量與量縮時期失真） ---
# 1. 外資當日買賣超佔成交量比例（+1 是為了防止極端情況除以零）
df['Foreign_Ratio_1d'] = df['Foreign_Net'] / (df['Volume'] + 1)
# 2. 外資近 5 日累計買賣超佔近 5 日總成交量比例（觀察外資波段連續買進力道）
df['Foreign_Ratio_5d'] = df['Foreign_Net'].rolling(5).sum() / (df['Volume'].rolling(5).sum() + 1)
# 3. 投信近 5 日累計買賣超佔近 5 日總成交量比例（觀察內資投信作帳力道）
df['Trust_Ratio_5d'] = df['Trust_Net'].rolling(5).sum() / (df['Volume'].rolling(5).sum() + 1)
# 4. 三大法人合計近 5 日買賣超佔近 5 日總成交量比例（整體法人合力方向）
total_inst_net = df['Foreign_Net'] + df['Trust_Net'] + df['Dealer_Net']
df['Total_Inst_Ratio_5d'] = total_inst_net.rolling(5).sum() / (df['Volume'].rolling(5).sum() + 1)

# ==========================================
# 步驟 3：定義預測目標 (上漲為 1、平盤為 0、下跌為 -1)
# ==========================================
# 設定我們要預測「未來幾天」後的表現，這裡設為 5 個交易日（一週）
future_days = 5
# 計算未來 5 天的真實報酬率：把 5 天後的收盤價往上移（shift(-5)）跟今天比，算出漲跌幅
df['Future_Return'] = df['Close'].shift(-future_days) / df['Close'] - 1

# 定義三種漲跌條件清單：
conditions = [
    df['Future_Return'] > 0.03,   # 條件一：未來 5 天報酬率大於 3% (0.03)
    df['Future_Return'] < -0.03   # 條件二：未來 5 天報酬率小於 -3% (-0.03)
]
# 定義對應的目標標籤（順序必須跟上面的條件一模一樣）：
choices = [
    1,   # 符合條件一（大於 3%），標記為 1（上漲）
    -1   # 符合條件二（小於 -3%），標記為 -1（下跌）
]
# 使用 np.select 進行多條件分類，若以上兩個條件都不符合（介於 3% ~ -3%），預設值（default）給 0（平盤）
df['Target'] = np.select(conditions, choices, default=0)

# 刪除含有空值（NaN）的資料列（例如前 60 天算不出季線，以及最後 5 天還不知道未來股價）
df_clean = df.dropna().copy()

# 列出所有要交給 AI 模型參考的「特徵指標名稱清單」（9 個技術指標 ＋ 4 個法人籌碼指標 ＝ 共 13 個）
features = [
    'Return_5d', 'Return_20d', 'BIAS_5', 'BIAS_20', 'BIAS_60',
    'RSI_14', 'MACD_Hist', 'Vol_Ratio', 'Volatility_20d',
    'Foreign_Ratio_1d', 'Foreign_Ratio_5d', 'Trust_Ratio_5d', 'Total_Inst_Ratio_5d'
]

# 從乾淨的表格中，只挑出上述 13 個特徵欄位作為「題目（X）」
X = df_clean[features]
# 從乾淨的表格中，挑出 Target 欄位作為「標準答案（y）」
y = df_clean['Target']

# ==========================================
# 步驟 4：切分訓練集與測試集 (嚴格遵守時間先後順序)
# ==========================================
# 計算前 80% 資料的切分點位置（假設有 1000 天資料，第 800 天就是切分點）
split_idx = int(len(df_clean) * 0.8)
# 切出前 80% 的歷史資料當作「考古題（X_train）」，以及後 20% 的近期資料當作「模擬考題（X_test）」
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
# 同樣切出前 80% 的歷史答案（y_train），以及後 20% 的近期真實答案（y_test）
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

# ==========================================
# 步驟 5：建立並訓練 LightGBM 模型，然後進行考試評估
# ==========================================
# 初始化一個 LightGBM 分類器模型（保留你原本復原的參數設定）
model = lgb.LGBMClassifier(
    n_estimators=70,      # 設定要連續訓練 70 棵決策樹來接力修正錯誤
    learning_rate=0.05,    # 設定學習率為 0.05（每棵樹修正的幅度小一點，模型會比較穩健）
    max_depth=3,           # 限制每棵決策樹最多只能往下問 3 層問題（防止模型死背歷史雜訊）
    random_state=42,       # 固定隨機種子，確保你每次重新執行程式跑出來的結果都一模一樣
    verbose=-1             # 關閉訓練過程中的繁瑣系統警告訊息，讓畫面保持乾淨
)

# 讓模型開始閱讀考古題（X_train）與標準答案（y_train），從中尋找規律
model.fit(X_train, y_train)

# 訓練完成後，拿沒看過的近期資料（X_test）讓模型預測是上漲（1）、平盤（0）還是下跌（-1）
y_pred = model.predict(X_test)

# 比對模型的預測（y_pred）與真實結果（y_test），印出整體預測準確率（格式化成百分比）
print(f"測試集三分類整體準確率: {accuracy_score(y_test, y_pred):.2%}\n")
# 印出標題文字
print("詳細分類報告（-1=下跌, 0=平盤, 1=上漲）:")
# 印出更細部的評估指標（加上 zero_division=0 防止某個類別完全沒被猜中時出現警告訊息）
print(classification_report(y_test, y_pred, zero_division=0))

# ==========================================
# 步驟 6：檢視特徵重要性（改為繪製熱力圖 Heatmap）
# ==========================================
# 建立一個新的表格，把「指標名稱」與模型給出的「重要性分數」排在一起，並由高到低排序
importance_df = pd.DataFrame({
    'Feature': features,                        # 第一欄放指標名稱
    'Importance': model.feature_importances_    # 第二欄放該指標在決策樹中被使用的次數（分數）
}).sort_values(by='Importance', ascending=False) # 依照分數由大到小（ascending=False）排序

# 印出文字版排行榜（保留在終端機方便對照）
print("\n模型最看重的指標排名:")
print(importance_df.to_string(index=False))

# --- 開始繪製熱力圖 ---
# 設定圖表中文字型（使用微軟正黑體 Microsoft JhengHei，避免 Windows 電腦標題出現亂碼方塊）
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei', 'SimHei', 'Arial Unicode MS']
# 解決負號（-）在圖表中顯示異常的問題
plt.rcParams['axes.unicode_minus'] = False

# 將 Feature 欄位設為表格索引（當作熱力圖的 Y 軸標籤），只留下 Importance 數值欄供熱力圖上色
heatmap_data = importance_df.set_index('Feature')

# 建立畫布，設定圖片大小為寬 6 英吋、高 8 英吋
plt.figure(figsize=(6, 8))

# 使用 seaborn 繪製熱力圖：
sns.heatmap(
    heatmap_data,          # 傳入整理好的 2 維數據表格
    annot=True,            # 在每個色塊正中央顯示具體的分數數字（True = 顯示）
    fmt='d',               # 數字格式設為整數（d = integer，避免出現小數點）
    cmap='YlOrRd',         # 設定顏色漸層主題（YlOrRd = 黃 -> 橘 -> 紅，分數越高顏色越深紅）
    cbar=True,             # 在右側顯示顏色深淺與分數的對照色條（Colorbar）
    linewidths=1,          # 設定每個方格之間的白色分隔線寬度，讓視覺更清晰
    linecolor='white'      # 設定分隔線顏色為白色
)

# 設定圖表主標題（帶入股票代號）
plt.title(f'{ticker_symbol} 模型特徵重要性熱力圖', fontsize=14, pad=15)
# 設定 X 軸標籤文字
plt.xlabel('權重分數', fontsize=11)
# 設定 Y 軸標籤文字
plt.ylabel('技術與籌碼指標', fontsize=11)

# 自動調整圖表邊界，避免左側較長的英文指標名稱（如 Total_Inst_Ratio_5d）被裁切掉
plt.tight_layout()

# 將熱力圖直接存成高解析度圖片檔（方便你隨時打開或傳給別人看）
plt.savefig('feature_importance_heatmap.png', dpi=300)
print("\n✅ 熱力圖已成功儲存為圖片：feature_importance_heatmap.png")

# 在螢幕上跳出視窗顯示熱力圖（若不需要彈出視窗，可將這行加上 # 註解掉）
plt.show()

# ==========================================
# 步驟 7：預測「今天（最新交易日）」往後算未來 5 天的漲跌
# ==========================================
# 從原始表格 df 中，抓出「最後一列（iloc[-1]）」的特徵數據（也就是最新一個交易日的指標）
latest_data = df[features].iloc[[-1]]

# 取得最新這筆資料的日期字串（格式化成 YYYY-MM-DD 方便閱讀）
latest_date = latest_data.index[0].strftime('%Y-%m-%d')

# 讓訓練好的模型進行最終預測：輸出 1（上漲）、0（平盤）或 -1（下跌）
future_pred = model.predict(latest_data)[0]

# 取得模型對這三個類別的個別預測機率陣列（注意：順序會依照 model.classes_ 排列，即 [-1, 0, 1]）
probs = model.predict_proba(latest_data)[0]
# 將類別標籤（-1, 0, 1）與對應的機率值配對成字典，方便精準抓出各自機率
prob_dict = dict(zip(model.classes_, probs))

# 印出分隔線與最終預測結果
print("\n" + "="*45)
print(f"資料基準日（最新交易日）: {latest_date}")
print(f"預測目標股票代號: {ticker_symbol}")
print(f"模型最終預測結果: {future_pred}  (1=上漲>3%, 0=平盤, -1=下跌<-3%)")
print("-" * 45)
# 分別印出三種情境的信心機率
print(f"看漲機率 ( 1 / 漲超 3%): {prob_dict.get(1, 0):.2%}")
print(f"平盤機率 ( 0 / -3%~3% ): {prob_dict.get(0, 0):.2%}")
print(f"看跌機率 (-1 / 跌破-3%): {prob_dict.get(-1, 0):.2%}")
print("-" * 45)

# 用白話文印出操作建議提示
if future_pred == 1:
    print("解讀：模型看多（1），預期未來 5 個交易日有較高機率上漲超過 3%。")
elif future_pred == -1:
    print("解讀：模型看空（-1），預期未來 5 個交易日有較高機率下跌超過 3%，建議避開或偏空操作。")
else:
    print("解讀：模型看平盤（0），預期未來 5 個交易日股價將在 -3% 至 +3% 之間震盪整理。")
print("="*45)
