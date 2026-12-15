# CSV 快取版（2026-12-14）：以 Chen 上傳的目前程式（精簡 12 個特徵原版，
# 預設 2324、6 年、門檻 2.5%）為底，僅改資料下載方式，特徵、模型、
# 回測邏輯與側邊欄預設值都不變。原始資料存放在程式旁的 data_cache/ 資料夾，
# 之後只下載缺少或需要重疊更新的區間；按側邊欄「強制更新資料」可立即重抓。
# 另含 guarded 資料品質警告（2026-12-14 加入）：大盤或法人資料被靜默補 0 時跳警告，
# 僅警告、不改特徵、模型與數值。
# 精簡 12 個特徵版（2026-12-10，由保守 16 個特徵版再精簡而來）
# 在 16 個版基礎上再砍 4 個：Return_1d、Return_20d、Volatility_20d、Foreign_Ratio_1d。
# 理由：Return_1d 最吵且被 Return_3d/5d 蓋掉；Return_20d 與 BIAS_20 重複；
# Volatility_20d 與 ATR_Ratio_14 重複；Foreign_Ratio_1d 最吵且被 5 日版蓋掉。
# 其餘第一階段改動（Ensemble、全部資料重訓、留白切分、門檻提示）維持不變。
# 被砍的特徵連計算都移除。最長暖身仍為 20 天（BIAS_20 與 Vol_Ratio）。
# 3. 評估與預測分開：預測今天前先用全部乾淨資料重訓一次。
# 4. 訓練/測試切分加入留白 gap，避免訓練標籤吃到測試期價格。
# 5. 平盤佔比過高時提醒試較低門檻。其餘介面與回測邏輯維持原樣。
import inspect
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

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

st.set_page_config(
    page_title="台股 AI 多空預測系統 (技術面 + 籌碼面)",
    page_icon="📈",
    layout="wide"
)
st.title("📈 台股 AI 多空預測專題儀表板")
st.markdown("結合 **Yahoo Finance 技術指標** 與 **FinMind 三大法人籌碼**，透過機器學習預測未來股價趨勢。")

# ==========================================
# CSV 本地快取（2026-12-14 新增）
# 快取的是原始資料（股價、大盤、三大法人、股票基本資料），不是算好的特徵，
# 所以改預測天數、門檻、訓練比例或模型時都不需要重新下載。
# 每個 CSV 旁有一個 .meta.json，記錄已涵蓋的起始日與上次檢查時間，
# 用來判斷頭端是否缺資料、以及避免短時間內重複打網路。
# ==========================================
BASE_DIR = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
CACHE_DIR = BASE_DIR / 'data_cache'
OVERLAP_DAYS = 10          # 股價尾端重疊更新天數（盤中未完成、修正資料）
INST_OVERLAP_DAYS = 14     # 法人尾端重疊更新天數（晚公布、修正資料）
STOCK_INFO_MAX_AGE_DAYS = 7
PRICE_FULL_REFRESH_DAYS = 30  # auto_adjust 歷史價格會因除息整段重算，定期全量刷新
RECHECK_HOURS = 3          # 尾端缺資料時，至少間隔這麼久才再打網路檢查
PRICE_DECIMALS = 2         # CSV 裡股價保留的小數位數（比照一般股票軟體的 2 位）
MARKET_FINAL_HOUR = 14     # 台股 13:30 收盤，14:00 後才把當日股價視為定版
INTRADAY_REFRESH_MINUTES = 30  # 盤中已存到當日半成品時，至少間隔這麼久才重抓尾端
CACHE_STATUS = []
CACHE_WARNINGS = []


def _safe_cache_name(ticker):
    return ''.join(ch for ch in ticker if ch.isalnum() or ch in '._-')


def _desired_start(period_str):
    years = int(str(period_str).rstrip('y'))
    return (pd.Timestamp.today().normalize() - pd.DateOffset(years=years)).date()


def _meta_path(csv_path):
    return csv_path.with_name(csv_path.stem + '.meta.json')


def _read_meta(csv_path):
    try:
        return json.loads(_meta_path(csv_path).read_text(encoding='utf-8'))
    except Exception:
        return {}


def _write_meta(csv_path, meta):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = _meta_path(csv_path)
    tmp_path = meta_path.with_name(meta_path.name + '.tmp')
    tmp_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp_path, meta_path)


def _write_csv_atomic(df, csv_path, index_label=None):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = csv_path.with_name(csv_path.name + '.tmp')
    df.to_csv(tmp_path, index=index_label is not None, index_label=index_label,
              date_format='%Y-%m-%d', encoding='utf-8')
    os.replace(tmp_path, csv_path)


def _round_price_df(df):
    # Yahoo 還原價原始值有 14 位小數，存進 CSV 前先整理：
    # 價格留 2 位、成交量存整數、股利／分割留 6 位。
    rounded = df.copy()
    for col in rounded.columns:
        if col in ('Open', 'High', 'Low', 'Close', 'Adj Close'):
            rounded[col] = rounded[col].round(PRICE_DECIMALS)
        elif col == 'Volume':
            rounded[col] = rounded[col].round(0)
            if rounded[col].notna().all():
                rounded[col] = rounded[col].astype('int64')
        elif pd.api.types.is_numeric_dtype(rounded[col]):
            rounded[col] = rounded[col].round(6)
    return rounded


def _round_inst_df(df):
    rounded = df.copy()
    for col in ('buy', 'sell'):
        if col in rounded.columns:
            rounded[col] = rounded[col].round(0)
            if rounded[col].notna().all():
                rounded[col] = rounded[col].astype('int64')
    return rounded


def _values_differ(old_df, new_df):
    if list(old_df.columns) != list(new_df.columns) or len(old_df) != len(new_df):
        return True
    for col in old_df.columns:
        if pd.api.types.is_numeric_dtype(old_df[col]) and pd.api.types.is_numeric_dtype(new_df[col]):
            if not np.allclose(old_df[col].astype(float), new_df[col].astype(float),
                               rtol=0, atol=1e-9, equal_nan=True):
                return True
        elif not old_df[col].equals(new_df[col]):
            return True
    return False


def _read_price_csv(csv_path):
    # 回傳 (df, needs_reformat)：舊 CSV 小數位數太多時，標記需要整理重寫。
    if not csv_path.exists():
        return None, False
    try:
        df = pd.read_csv(csv_path, parse_dates=['Date'], index_col='Date')
        if df.empty:
            return None, False
        df.index = pd.to_datetime(df.index).tz_localize(None)
        df = df[~df.index.duplicated(keep='last')].sort_index()
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        rounded_df = _round_price_df(df)
        return rounded_df, _values_differ(df, rounded_df)
    except Exception:
        CACHE_WARNINGS.append(f'本地快取 {csv_path.name} 讀取失敗，將重新下載；原檔案在下載成功前不會被覆寫。')
        return None, False


def _merge_price(old_df, new_df):
    if old_df is None or old_df.empty:
        merged = new_df.copy()
    elif new_df is None or new_df.empty:
        merged = old_df.copy()
    else:
        merged = pd.concat([old_df, new_df])
    merged = merged[~merged.index.duplicated(keep='last')].sort_index()
    return merged


def _recheck_due(meta):
    last_checked = meta.get('last_checked')
    if not last_checked:
        return True
    try:
        return datetime.now() - datetime.fromisoformat(last_checked) >= timedelta(hours=RECHECK_HOURS)
    except Exception:
        return True


def _tail_refresh_due(cached_last_date, meta, now=None):
    """判斷股價尾端是否要重抓。

    快取最後一列若就是今天，那列可能是盤中半成品（收盤價與成交量都還沒定版），
    不能因為日期等於今天就當成完整資料：盤中每 30 分鐘可重抓一次，
    14:00 後若上次檢查還在定版時間之前，一定要再重抓一次換成收盤定版。
    """
    now = now or datetime.now()
    today = now.date()
    if cached_last_date < today:
        return _recheck_due(meta)
    if cached_last_date > today:
        return False
    last_checked = meta.get('last_checked')
    try:
        last_checked_dt = datetime.fromisoformat(last_checked) if last_checked else None
    except Exception:
        last_checked_dt = None
    if last_checked_dt is None or last_checked_dt.date() < today:
        return True
    final_time = now.replace(hour=MARKET_FINAL_HOUR, minute=0, second=0, microsecond=0)
    if now >= final_time:
        return last_checked_dt < final_time
    return now - last_checked_dt >= timedelta(minutes=INTRADAY_REFRESH_MINUTES)


def _download_yahoo_range(ticker, start_date, end_date_exclusive):
    history_kwargs = {
        'start': start_date.strftime('%Y-%m-%d'),
        'end': end_date_exclusive.strftime('%Y-%m-%d'),
        'auto_adjust': True,
    }
    # yfinance 的 rounding=True 會依 Yahoo 的 priceHint 四捨五入，通常就是 2 位小數；
    # 舊版若不支援這個參數就不傳，存 CSV 前的 _round_price_df 仍會整理成 2 位。
    if 'rounding' in inspect.signature(yf.Ticker(ticker).history).parameters:
        history_kwargs['rounding'] = True
    df = yf.Ticker(ticker).history(**history_kwargs)
    if df is None or df.empty:
        return pd.DataFrame()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return _round_price_df(df.sort_index())


def _load_yahoo_cached(ticker, period_str, force_refresh, label):
    """回傳 (df, actual_ticker)。有本地 CSV 就只補缺少／重疊區間。"""
    desired_start = _desired_start(period_str)
    today = pd.Timestamp.today().date()
    end_exclusive = today + timedelta(days=1)

    # 之前 .TW 抓不到、改用 .TWO 並已建快取時，直接沿用 .TWO 快取。
    actual_ticker = ticker
    if ticker.endswith('.TW'):
        alt_ticker = ticker.replace('.TW', '.TWO')
        own_cache = CACHE_DIR / f'{_safe_cache_name(ticker)}_price.csv'
        alt_cache = CACHE_DIR / f'{_safe_cache_name(alt_ticker)}_price.csv'
        if alt_cache.exists() and not own_cache.exists():
            actual_ticker = alt_ticker

    csv_path = CACHE_DIR / f'{_safe_cache_name(actual_ticker)}_price.csv'
    cached_df, cache_needs_reformat = _read_price_csv(csv_path)
    meta = _read_meta(csv_path)

    ranges = []
    full_refresh = False
    if cached_df is None:
        ranges.append((desired_start, end_exclusive))
        full_refresh = True
    elif force_refresh:
        ranges.append((desired_start, end_exclusive))
        full_refresh = True
    else:
        last_full = meta.get('last_full_refresh')
        try:
            full_due = (not last_full) or (
                today - datetime.fromisoformat(last_full).date()
            ).days >= PRICE_FULL_REFRESH_DAYS
        except Exception:
            full_due = True
        if full_due:
            ranges.append((desired_start, end_exclusive))
            full_refresh = True
        else:
            requested_start = meta.get('requested_start')
            try:
                covered_start = datetime.fromisoformat(requested_start).date() if requested_start else cached_df.index[0].date()
            except Exception:
                covered_start = cached_df.index[0].date()
            if desired_start < covered_start - timedelta(days=7):
                # 歷史區間拉長，只補頭端缺的那段。
                ranges.append((desired_start, cached_df.index[0].date() + timedelta(days=OVERLAP_DAYS)))
            if _tail_refresh_due(cached_df.index[-1].date(), meta):
                # 尾端缺新資料，或最後一列是今天的盤中半成品：
                # 重疊更新最近一段，覆蓋盤中／修正前的舊值。
                ranges.append((cached_df.index[-1].date() - timedelta(days=OVERLAP_DAYS), end_exclusive))

    downloaded_rows = 0
    download_attempted = bool(ranges)
    download_failed = False
    merged_df = cached_df
    for range_start, range_end in ranges:
        try:
            new_df = _download_yahoo_range(actual_ticker, range_start, range_end)
        except Exception:
            new_df = pd.DataFrame()
        if new_df.empty:
            download_failed = True
            continue
        downloaded_rows += len(new_df)
        merged_df = _merge_price(merged_df, new_df)

    if merged_df is None or merged_df.empty:
        # .TW 完全抓不到且沒有快取時，沿用原版的 .TWO 防呆。
        if actual_ticker.endswith('.TW'):
            return _load_yahoo_cached(
                actual_ticker.replace('.TW', '.TWO'), period_str, force_refresh, label)
        CACHE_WARNINGS.append(f'{label}資料下載失敗，且沒有本地快取可用。')
        CACHE_STATUS.append(f'{label}：無本地快取，本次下載 0 列')
        return pd.DataFrame(), actual_ticker

    merged_df = _round_price_df(merged_df)
    reformatted = False
    if downloaded_rows > 0:
        _write_csv_atomic(merged_df, csv_path, index_label='Date')
        old_requested = meta.get('requested_start')
        try:
            covered_start = min(desired_start, datetime.fromisoformat(old_requested).date()) if old_requested else desired_start
        except Exception:
            covered_start = desired_start
        meta['requested_start'] = covered_start.isoformat()
        meta['last_checked'] = datetime.now().isoformat(timespec='seconds')
        if full_refresh:
            meta['last_full_refresh'] = today.isoformat()
        _write_meta(csv_path, meta)
    elif download_attempted:
        # 下載失敗／回空時保留舊快取，只更新檢查時間避免一直重打網路。
        meta['last_checked'] = datetime.now().isoformat(timespec='seconds')
        _write_meta(csv_path, meta)
        CACHE_WARNINGS.append(
            f'{label}本次下載失敗或回傳空資料，改用本地快取'
            f'（資料至 {merged_df.index[-1].date()}）。')
    if downloaded_rows == 0 and cache_needs_reformat:
        # 舊版 CSV 小數位數太多：不用重新下載，直接把本地檔案整理重寫一次。
        _write_csv_atomic(merged_df, csv_path, index_label='Date')
        reformatted = True

    sliced_df = merged_df[merged_df.index >= pd.Timestamp(desired_start)].copy()
    CACHE_STATUS.append(
        f'{label}：本地快取 {merged_df.index[0].date()} 至 {merged_df.index[-1].date()}，'
        f'共 {len(merged_df)} 列；本次下載 {downloaded_rows} 列'
        + ('；已整理 CSV 小數位數' if reformatted else ''))
    return sliced_df, actual_ticker


def _read_inst_csv(csv_path):
    # 回傳 (df, needs_reformat)，理由同 _read_price_csv。
    if not csv_path.exists():
        return None, False
    try:
        df = pd.read_csv(csv_path, parse_dates=['date'], dtype={'stock_id': str})
        if df.empty:
            return None, False
        df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
        df['buy'] = pd.to_numeric(df['buy'], errors='coerce').fillna(0)
        df['sell'] = pd.to_numeric(df['sell'], errors='coerce').fillna(0)
        df = df.drop_duplicates(subset=['date', 'name'], keep='last').sort_values('date')
        rounded_df = _round_inst_df(df)
        return rounded_df, _values_differ(df, rounded_df)
    except Exception:
        CACHE_WARNINGS.append(f'本地快取 {csv_path.name} 讀取失敗，將重新下載；原檔案在下載成功前不會被覆寫。')
        return None, False


def _download_inst_range(stock_id, start_date, end_date_exclusive):
    dl = DataLoader()
    kwargs = {'stock_id': stock_id, 'start_date': start_date.strftime('%Y-%m-%d')}
    # FinMind 版本不同，end_date 參數不一定存在，有支援才傳。
    if 'end_date' in inspect.signature(dl.taiwan_stock_institutional_investors).parameters:
        kwargs['end_date'] = (end_date_exclusive - timedelta(days=1)).strftime('%Y-%m-%d')
    df = dl.taiwan_stock_institutional_investors(**kwargs)
    if df is None or df.empty:
        return pd.DataFrame()
    keep_cols = [c for c in ['date', 'stock_id', 'name', 'buy', 'sell'] if c in df.columns]
    df = df[keep_cols].copy()
    df['date'] = pd.to_datetime(df['date']).dt.tz_localize(None)
    df['stock_id'] = df['stock_id'].astype(str)
    df['buy'] = pd.to_numeric(df['buy'], errors='coerce').fillna(0)
    df['sell'] = pd.to_numeric(df['sell'], errors='coerce').fillna(0)
    return _round_inst_df(df.sort_values('date'))


def _load_inst_cached(stock_id, desired_start, force_refresh):
    today = pd.Timestamp.today().date()
    end_exclusive = today + timedelta(days=1)
    csv_path = CACHE_DIR / f'{stock_id}_institutional.csv'
    cached_df, cache_needs_reformat = _read_inst_csv(csv_path)
    meta = _read_meta(csv_path)

    ranges = []
    if cached_df is None:
        ranges.append((desired_start, end_exclusive))
    else:
        requested_start = meta.get('requested_start')
        try:
            covered_start = datetime.fromisoformat(requested_start).date() if requested_start else cached_df['date'].min().date()
        except Exception:
            covered_start = cached_df['date'].min().date()
        if desired_start < covered_start - timedelta(days=7):
            ranges.append((desired_start, cached_df['date'].min().date() + timedelta(days=INST_OVERLAP_DAYS)))
        if force_refresh or (cached_df['date'].max().date() < today and _recheck_due(meta)):
            ranges.append((cached_df['date'].max().date() - timedelta(days=INST_OVERLAP_DAYS), end_exclusive))

    downloaded_rows = 0
    download_attempted = bool(ranges)
    merged_df = cached_df
    for range_start, range_end in ranges:
        try:
            new_df = _download_inst_range(stock_id, range_start, range_end)
        except Exception:
            new_df = pd.DataFrame()
        if new_df.empty:
            continue
        downloaded_rows += len(new_df)
        merged_df = new_df if merged_df is None or merged_df.empty else pd.concat([merged_df, new_df])
        merged_df = merged_df.drop_duplicates(subset=['date', 'name'], keep='last').sort_values('date')

    if merged_df is None or merged_df.empty:
        CACHE_WARNINGS.append('三大法人資料下載失敗，且沒有本地快取可用，籌碼特徵將以 0 計算。')
        CACHE_STATUS.append('三大法人：無本地快取，本次下載 0 列')
        return pd.DataFrame()

    merged_df = _round_inst_df(merged_df)
    reformatted = False
    if downloaded_rows > 0:
        _write_csv_atomic(merged_df, csv_path)
        old_requested = meta.get('requested_start')
        try:
            covered_start = min(desired_start, datetime.fromisoformat(old_requested).date()) if old_requested else desired_start
        except Exception:
            covered_start = desired_start
        meta['requested_start'] = covered_start.isoformat()
        meta['last_checked'] = datetime.now().isoformat(timespec='seconds')
        _write_meta(csv_path, meta)
    elif download_attempted:
        meta['last_checked'] = datetime.now().isoformat(timespec='seconds')
        _write_meta(csv_path, meta)
        CACHE_WARNINGS.append(
            f'三大法人本次下載失敗或回傳空資料，改用本地快取'
            f'（資料至 {merged_df["date"].max().date()}）。')
    if downloaded_rows == 0 and cache_needs_reformat:
        _write_csv_atomic(merged_df, csv_path)
        reformatted = True

    CACHE_STATUS.append(
        f'三大法人：本地快取 {merged_df["date"].min().date()} 至 {merged_df["date"].max().date()}，'
        f'共 {len(merged_df)} 列；本次下載 {downloaded_rows} 列'
        + ('；已整理 CSV 小數位數' if reformatted else ''))
    return merged_df[merged_df['date'] >= pd.Timestamp(desired_start)].copy()


def get_tw_stock_info(force_refresh=False):
    csv_path = CACHE_DIR / 'stock_info.csv'
    cached_df = None
    if csv_path.exists():
        try:
            cached_df = pd.read_csv(csv_path, dtype=str).fillna('')
            if cached_df.empty:
                cached_df = None
        except Exception:
            CACHE_WARNINGS.append('本地快取 stock_info.csv 讀取失敗，將重新下載。')
            cached_df = None

    cache_age_days = None
    if csv_path.exists():
        cache_age_days = (datetime.now() - datetime.fromtimestamp(csv_path.stat().st_mtime)).days
    needs_download = (
        force_refresh or cached_df is None
        or cache_age_days is None or cache_age_days >= STOCK_INFO_MAX_AGE_DAYS
    )

    info_df = cached_df
    downloaded_rows = 0
    if needs_download:
        try:
            dl = DataLoader()
            downloaded_df = dl.taiwan_stock_info()
            if downloaded_df is not None and not downloaded_df.empty:
                downloaded_df = downloaded_df[['stock_id', 'stock_name', 'type']].copy()
                downloaded_df['stock_id'] = downloaded_df['stock_id'].astype(str)
                downloaded_df = downloaded_df.drop_duplicates(subset=['stock_id'], keep='last')
                _write_csv_atomic(downloaded_df, csv_path)
                info_df = downloaded_df
                downloaded_rows = len(downloaded_df)
        except Exception:
            pass
        if downloaded_rows == 0 and cached_df is not None:
            CACHE_WARNINGS.append('股票基本資料本次下載失敗，改用本地快取。')

    if info_df is None or info_df.empty:
        CACHE_WARNINGS.append('股票基本資料下載失敗，且沒有本地快取可用，將以預設上市後綴 .TW 處理。')
        CACHE_STATUS.append('股票基本資料：無本地快取，本次下載 0 列')
        return {}

    info_df = info_df.drop_duplicates(subset=['stock_id'], keep='last')
    CACHE_STATUS.append(f'股票基本資料：本地快取共 {len(info_df)} 列；本次下載 {downloaded_rows} 列')
    return info_df.set_index('stock_id')[['stock_name', 'type']].to_dict('index')

def resolve_ticker(user_input):
    clean_id = user_input.strip().upper().split(".")[0]
    info = stock_info_dict.get(clean_id)
    if info:
        name = info['stock_name']
        suffix = ".TWO" if info['type'] == 'tpex' else ".TW"
        market = "上櫃" if info['type'] == 'tpex' else "上市"
        return f"{clean_id}{suffix}", name, market
    else:
        return f"{clean_id}.TW", "未知名稱", "預設上市"

st.sidebar.header("⚙️ 模型與參數設定")
force_refresh = st.sidebar.button(
    "🔄 強制更新資料",
    help="立即重新下載股價、大盤與三大法人資料並更新本地 CSV 快取；平常只會下載缺少的區間。",
)
stock_info_dict = get_tw_stock_info(force_refresh=force_refresh)
raw_input = st.sidebar.text_input("輸入台股代碼 (直接輸入數字即可)", value="2324")
ticker_symbol, stock_name, market_type = resolve_ticker(raw_input)
st.sidebar.caption(f"✅ 已自動辨識：**{stock_name} ({ticker_symbol})**｜{market_type}")
period = st.sidebar.selectbox(
    "歷史資料區間",
    options=[f"{i}y" for i in range(1, 11)],
    index=5,
    format_func=lambda x: f"{x.replace('y', '')} 年"
)
future_days = st.sidebar.slider("預測未來幾天表現 (交易日)", min_value=1, max_value=20, value=5)
threshold = st.sidebar.slider("漲跌幅定義門檻 (%)", min_value=1.0, max_value=10.0, value=2.5, step=0.5) / 100
split_ratio = st.sidebar.slider("訓練集比例", min_value=0.6, max_value=0.9, value=0.8, step=0.05)
ENSEMBLE_LABEL = "Ensemble (三模型平均)"
model_choice = st.sidebar.selectbox(
    "選擇預測模型",
    options=[ENSEMBLE_LABEL, "LightGBM", "XGBoost", "Random Forest (隨機森林)"]
)
use_balanced = st.sidebar.checkbox(
    "啟用類別平衡 (Class Weight Balanced)",
    value=True,
    help="提高少數類別（大漲/大跌）的訓練權重，避免模型因為平盤天數較多而全部預測成平盤。"
)
use_full_retrain = st.sidebar.checkbox(
    "評估後用全部資料重訓（預測今天用）",
    value=True,
    help="評分仍用訓練集模型，預測最新一天前再用全部乾淨資料重訓一次，避免最近約 20% 的行情完全沒學到。"
)
min_confidence = st.sidebar.slider(
    "買進最低信心機率門檻 (%)",
    min_value=30, max_value=70, value=45, step=5,
    help="全域套用至「今日最新預測」與「歷史回測」：看漲機率須達此門檻才觸發看漲訊號。"
) / 100
st.sidebar.markdown("---")
st.sidebar.info("💡 提示：調整左側參數後，右側今日預測、圖表與回測結果會同步重新計算。第一階段預設為 Ensemble + 全部資料重訓。")

def load_and_process_data(ticker, period_str, f_days, thresh, force_refresh=False):
    # 原始資料先讀本地 CSV，只下載缺少／重疊區間；特徵計算與原版完全相同。
    desired_start = _desired_start(period_str)
    df, actual_ticker = _load_yahoo_cached(ticker, period_str, force_refresh, '個股股價')
    if df is None or df.empty:
        return None
    df = df.copy()
    df.index = df.index.tz_localize(None)
    mkt, _market_ticker = _load_yahoo_cached('^TWII', period_str, force_refresh, '大盤指數')
    if mkt is not None and not mkt.empty:
        mkt_close = mkt['Close'].reindex(df.index).ffill()
        df['Market_Return_5d'] = mkt_close.pct_change(5)
    else:
        df['Market_Return_5d'] = 0.0
    stock_id = actual_ticker.split('.')[0]
    inst_df = _load_inst_cached(stock_id, desired_start, force_refresh)
    if inst_df is not None and not inst_df.empty:
        inst_df = inst_df.copy()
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
    df['Return_3d'] = df['Close'].pct_change(3)
    df['Return_5d'] = df['Close'].pct_change(5)
    ma5 = df['Close'].rolling(window=5).mean()
    ma20 = df['Close'].rolling(window=20).mean()
    df['BIAS_5'] = (df['Close'] - ma5) / ma5
    df['BIAS_20'] = (df['Close'] - ma20) / ma20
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
    prev_close = df['Close'].shift(1)
    true_range = pd.concat([
        (df['High'] - df['Low']).abs(),
        (df['High'] - prev_close).abs(),
        (df['Low'] - prev_close).abs(),
    ], axis=1).max(axis=1)
    df['ATR_Ratio_14'] = true_range.rolling(window=14).mean() / df['Close']
    df['Close_Position'] = ((df['Close'] - df['Low']) / (df['High'] - df['Low']).replace(0, np.nan)).clip(0, 1).fillna(0.5)
    df['Foreign_Ratio_5d'] = df['Foreign_Net'].rolling(5).sum() / (df['Volume'].rolling(5).sum() + 1)
    df['Trust_Ratio_5d'] = df['Trust_Net'].rolling(5).sum() / (df['Volume'].rolling(5).sum() + 1)
    df['Future_Return'] = df['Close'].shift(-f_days) / df['Close'] - 1
    conditions = [
        df['Future_Return'] > thresh,
        df['Future_Return'] < -thresh
    ]
    choices = [0, 2]
    df['Target'] = np.select(conditions, choices, default=1)
    return df

with st.spinner(f"正在載入 {stock_name} ({ticker_symbol}) 股價與三大法人數據（優先使用本地 CSV 快取），請稍候..."):
    df = load_and_process_data(ticker_symbol, period, future_days, threshold, force_refresh=force_refresh)
for _cache_msg in CACHE_STATUS:
    st.sidebar.caption(f"💾 {_cache_msg}")
for _cache_warning in CACHE_WARNINGS:
    st.warning(f"⚠️ **資料快取警告**：{_cache_warning}")
if df is None:
    st.error(f"❌ 找不到「{raw_input}」的歷史股價資料，請確認股票代碼是否正確（例如：2330、2371、8069）。")
    st.stop()

# --- 資料品質檢查（guarded 警告，2026-12-14 加入 CSV 快取版，僅警告、不改特徵與模型）---
# 原版在 ^TWII 抓不到或 FinMind 回空表時會靜默補 0 且不報錯，
# 快取版若把補 0 的資料存進 CSV，之後每次跑都會沿用，
# 這裡把那三種情況直接顯示在頁面上，避免拿補 0 的資料做預測。
_dq_warnings = []
_mkt_series = df['Market_Return_5d'].dropna()
if len(_mkt_series) == 0 or bool((_mkt_series == 0).all()):
    _dq_warnings.append(
        "大盤資料可能抓取失敗：Market_Return_5d 全部為 0。"
        "這次預測結果先不要採信，請稍後重跑，或按側邊欄「強制更新資料」。"
    )
if bool((df['Foreign_Net'] == 0).all()) and bool((df['Trust_Net'] == 0).all()):
    _dq_warnings.append(
        "法人籌碼可能抓取失敗：外資與投信淨買賣超全部為 0（FinMind 可能回空表）。"
        "這次預測結果先不要採信，請稍後重跑，或按側邊欄「強制更新資料」。"
    )
elif len(df) >= 6:
    _latest_chip = df[['Foreign_Net', 'Trust_Net', 'Dealer_Net']].iloc[-1]
    _prev_chip = df[['Foreign_Net', 'Trust_Net', 'Dealer_Net']].iloc[-6:-1]
    if bool((_latest_chip == 0).all()) and bool((_prev_chip != 0).any().any()):
        _dq_warnings.append(
            "最新一列的三大法人淨買賣超全為 0、但前 5 天不是 0："
            "可能是當日籌碼尚未公布或日期未對齊，首頁預測的籌碼特徵會被低估。"
            "分頁二、三的歷史評估不受影響；首頁機率先不要採信，等資料齊了再看。"
            "（也可能當天真的全為 0，這只是警訊、不是確診。）"
        )
for _dq_msg in _dq_warnings:
    st.warning(f"⚠️ **資料品質警告**：{_dq_msg}")

features = [
    'Return_3d', 'Return_5d',
    'BIAS_5', 'BIAS_20',
    'RSI_14', 'MACD_Hist',
    'Vol_Ratio',
    'ATR_Ratio_14', 'Close_Position',
    'Foreign_Ratio_5d',
    'Trust_Ratio_5d',
    'Market_Return_5d',
]
assert len(features) == 12, f"精簡版應為 12 個特徵，實際為 {len(features)} 個：{features}"
df_clean = df.dropna().copy()
if len(df_clean) < 50:
    st.warning(f"⚠️ **{stock_name} ({ticker_symbol})** 的有效歷史交易資料僅有 **{len(df_clean)} 筆**，不足以訓練模型。請改選掛牌滿 1 年以上的股票！")
    st.stop()
_target_counts = df_clean['Target'].value_counts(normalize=True)
_flat_share = float(_target_counts.get(1, 0.0))
if _flat_share > 0.60:
    st.sidebar.warning(
        f"⚠️ 目前平盤佔比 {_flat_share:.0%}，門檻 ±{threshold*100:.1f}% 可能太高，"
        "模型容易一直猜平盤。建議試 2.0% 至 2.5%，再看分頁二看漲 / 看跌的 F1 分數。"
    )
X = df_clean[features]
y = df_clean['Target']
split_idx = int(len(df_clean) * split_ratio)
gap_days = int(future_days)
train_end_idx = split_idx - gap_days
if train_end_idx < 50:
    train_end_idx = split_idx
X_train, X_test = X.iloc[:train_end_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:train_end_idx], y.iloc[split_idx:]
test_dates = df_clean.index[split_idx:]
test_prices = df_clean['Close'].iloc[split_idx:]
if y_train.nunique() < 3:
    st.warning(f"⚠️ 在目前門檻（**±{threshold*100:.1f}%**）下，訓練集缺乏部分漲跌類別（僅 {y_train.nunique()} 種），請調低門檻或拉長歷史區間！")
    st.stop()
cw_setting = "balanced" if use_balanced else None
ALL_CLASSES = [0, 1, 2]

def build_model(model_name):
    if model_name == "LightGBM":
        return lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.03, max_depth=4,
            num_leaves=31, min_child_samples=40,
            subsample=0.9, colsample_bytree=0.9,
            class_weight=cw_setting, random_state=42, verbose=-1
        )
    if model_name == "XGBoost":
        return XGBClassifier(
            n_estimators=300, learning_rate=0.03, max_depth=4,
            subsample=0.9, colsample_bytree=0.9,
            random_state=42, eval_metric='mlogloss', n_jobs=-1
        )
    return RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=5,
        class_weight=cw_setting, random_state=42, n_jobs=-1
    )

def fit_model(model_name, X_fit, y_fit):
    model = build_model(model_name)
    if model_name == "XGBoost" and use_balanced:
        sample_weights = compute_sample_weight(class_weight='balanced', y=y_fit)
        model.fit(X_fit, y_fit, sample_weight=sample_weights)
    else:
        model.fit(X_fit, y_fit)
    return model

def aligned_proba(models, X_input):
    probs = np.zeros((len(X_input), len(ALL_CLASSES)), dtype=float)
    for model in models:
        p = model.predict_proba(X_input)
        for j, cls in enumerate(model.classes_):
            probs[:, ALL_CLASSES.index(int(cls))] += p[:, j]
    return probs / max(len(models), 1)

def averaged_importance(models):
    imps = []
    for model in models:
        imp = np.asarray(model.feature_importances_, dtype=float)
        if imp.sum() > 0:
            imp = imp / imp.sum()
        imps.append(imp)
    return np.mean(imps, axis=0)

_DISPLAY_TO_KEY = {
    "LightGBM": "LightGBM",
    "XGBoost": "XGBoost",
    "Random Forest (隨機森林)": "RandomForest",
}
if model_choice == ENSEMBLE_LABEL:
    eval_model_names = ["LightGBM", "XGBoost", "RandomForest"]
else:
    eval_model_names = [_DISPLAY_TO_KEY[model_choice]]
eval_models = [fit_model(name, X_train, y_train) for name in eval_model_names]
y_test_probs = aligned_proba(eval_models, X_test)
y_pred_raw = np.array(ALL_CLASSES)[np.argmax(y_test_probs, axis=1)]
test_up_probs = y_test_probs[:, 0]
y_pred = np.where((y_pred_raw == 0) & (test_up_probs < min_confidence), 1, y_pred_raw)
acc = accuracy_score(y_test, y_pred)
acc_raw = accuracy_score(y_test, y_pred_raw)
importance_values = averaged_importance(eval_models)
if use_full_retrain:
    final_models = [fit_model(name, X, y) for name in eval_model_names]
    final_model_note = "已用全部歷史資料重訓"
else:
    final_models = eval_models
    final_model_note = "僅用訓練集（未重訓）"
_latest_features = df[features].dropna()
latest_data = _latest_features.iloc[[-1]] if len(_latest_features) > 0 else df_clean[features].iloc[[-1]]
latest_date = latest_data.index[0].strftime('%Y/%m/%d')
latest_probs_arr = aligned_proba(final_models, latest_data)[0]
prob_dict = dict(zip(ALL_CLASSES, latest_probs_arr))
raw_future_pred = int(ALL_CLASSES[int(np.argmax(latest_probs_arr))])
latest_up_prob = prob_dict.get(0, 0)
is_filtered_out = (raw_future_pred == 0) and (latest_up_prob < min_confidence)
future_pred = 1 if is_filtered_out else raw_future_pred

st.header(f"🎯 {stock_name} ({ticker_symbol}) 最新交易日預測結果（基準日：{latest_date}）")
st.caption(f"今日預測模型：{final_model_note}｜評估模型與預測模型已分開，評估分數不受重訓影響。訓練 / 測試留白：{split_idx - train_end_idx} 天。")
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
tab1, tab2, tab3 = st.tabs([
    "📊 一、資料探索與切分 (EDA)",
    "🧠 二、模型評估與特徵重要性",
    "💹 三、實務買賣訊號回測"
])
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
    st.plotly_chart(fig_price, width="stretch")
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
        st.plotly_chart(fig_target, width="stretch")
        if _flat_share > 0.60:
            st.warning(f"平盤佔比 {_flat_share:.0%} 偏高，可試把門檻從 ±{threshold*100:.1f}% 調到 2.0% 至 2.5%。")
    with col_eda2:
        st.subheader("3. 特徵與未來報酬率相關性熱力圖")
        corr_cols = features + ['Future_Return']
        corr_matrix = df_clean[corr_cols].corr()   # corr() 預設就是 Pearson(皮爾森)
        fig_corr = px.imshow(
            corr_matrix, text_auto=".2f", aspect="auto",
            color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
            title=f"{len(features)} 項特徵 vs 未來報酬率 (Future_Return) 相關係數矩陣"
        )
        st.plotly_chart(fig_corr, width="stretch")
    st.subheader(f"4. {len(features)} 項特徵指標定義彙整表")
    feature_desc = pd.DataFrame([
        {"類別": "技術面", "特徵名稱": "Return_3d / 5d", "計算邏輯簡述": "過去 3 / 5 日收盤價漲跌幅", "金融意義": "衡量短線動能延續或過熱"},
        {"類別": "技術面", "特徵名稱": "BIAS_5 / BIAS_20", "計算邏輯簡述": "收盤價與 5/20 日均線乖離率", "金融意義": "判斷短期或波段是否超買/超賣"},
        {"類別": "技術面", "特徵名稱": "RSI_14", "計算邏輯簡述": "14 日相對強弱指標 (0~100)", "金融意義": "衡量買賣雙方力道強弱"},
        {"類別": "技術面", "特徵名稱": "MACD_Hist", "計算邏輯簡述": "MACD 快線 (DIF) 減慢線 (DEM)", "金融意義": "觀察多空趨勢與動能轉折"},
        {"類別": "技術面", "特徵名稱": "Vol_Ratio", "計算邏輯簡述": "當日量比 20 日均量", "金融意義": "辨識爆量攻擊"},
        {"類別": "技術面", "特徵名稱": "ATR_Ratio_14 / Close_Position", "計算邏輯簡述": "14 日真實波幅佔收盤價比 / 收盤價在當日高低區間的位置", "金融意義": "衡量暴衝程度與收盤強弱"},
        {"類別": "技術面", "特徵名稱": "Market_Return_5d", "計算邏輯簡述": "加權指數過去 5 日漲跌幅", "金融意義": "區分大盤帶動與個股自身強弱"},
        {"類別": "籌碼面", "特徵名稱": "Foreign_Ratio_5d", "計算邏輯簡述": "外資近 5 日淨買賣超佔成交量比", "金融意義": "觀察外資短線與波段佈局力道"},
        {"類別": "籌碼面", "特徵名稱": "Trust_Ratio_5d", "計算邏輯簡述": "投信近 5 日淨買賣超佔成交量比", "金融意義": "觀察內資投信季底作帳或波段買盤"}
    ])
    st.dataframe(feature_desc, width="stretch", hide_index=True)

with tab2:
    st.subheader(f"測試集整體準確率 (Accuracy)：{acc:.2%}（已套用買進信心門檻 ≥ {min_confidence:.0%}）")
    st.caption(f"未套用信心門檻的原始準確率：{acc_raw:.2%}。比較門檻與模型時，建議同時看原始準確率與看漲 / 看跌的 F1 分數，不要只看過濾後的準確率。")
    col_eval1, col_eval2 = st.columns(2)
    with col_eval1:
        st.markdown("#### 1. 特徵重要性排名 (技術面 vs 籌碼面)")
        imp_df = pd.DataFrame({
            'Feature': features,
            'Importance': importance_values
        }).sort_values(by='Importance', ascending=True)
        imp_df['類型'] = imp_df['Feature'].apply(lambda x: '法人籌碼指標' if 'Ratio' in x else ('大盤指標' if 'Market' in x else '技術面指標'))
        fig_imp = px.bar(
            imp_df, x='Importance', y='Feature', orientation='h', color='類型',
            color_discrete_map={'法人籌碼指標': '#ff7f0e', '技術面指標': '#1f77b4', '大盤指標': '#2ca02c'},
            title=f"{model_choice} 特徵重要性分數（已正規化）"
        )
        st.plotly_chart(fig_imp, width="stretch")
    with col_eval2:
        st.markdown("#### 2. 測試集混淆矩陣 (Confusion Matrix)")
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        labels_name = ['上漲 (0)', '平盤 (1)', '下跌 (2)']
        fig_cm = px.imshow(
            cm, x=labels_name, y=labels_name, text_auto=True, color_continuous_scale="Blues",
            labels=dict(x="模型預測類別", y="真實漲跌類別", color="次數"),
            title="預測結果 vs 真實結果對照"
        )
        st.plotly_chart(fig_cm, width="stretch")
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
        width="stretch"
    )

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
    st.plotly_chart(fig_sig, width="stretch")
    st.markdown("---")
    st.subheader("2. 模擬跟單回測：AI 策略 vs 買進持有 (Buy & Hold)")
    include_fee = st.checkbox(
        "計入台股真實交易成本（買進手續費 0.1425%、賣出手續費 0.1425% + 證交稅 0.3%）",
        value=True
    )
    eval_df['Daily_Ret'] = eval_df['Close'].pct_change().fillna(0)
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
    st.plotly_chart(fig_bt, width="stretch")
    st.caption(
        f"**紅色實線（AI 訊號跟單策略）**：照 AI 訊號操作——模型判斷看漲且信心機率達 {min_confidence:.0%} 門檻時，"
        f"隔天買進並持有 {future_days} 個交易日（期間再出現看漲訊號則延長持有，不重複買進）；"
        "沒有看漲訊號時空手，紅線的水平線段就代表空手期間。報酬已扣除買賣手續費與證交稅（勾選計入交易成本時）。"
    )
    st.caption(
        "**灰色虛線（買進持有 Buy & Hold）**：測試期第一天買進後完全不操作、抱到最後一天的累積報酬率，"
        "作為對照組——用來檢驗照 AI 訊號忙進忙出，是否真的比什麼都不做更好。"
        "兩條線都是累積報酬率（%），不是股價本身；AI 決定的是何時持有、何時空手，不預測股價走勢。"
    )