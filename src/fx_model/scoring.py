from __future__ import annotations

import os
import json
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import joblib
from twelvedata import TDClient

import urllib.request
import urllib.error

# ============================================================
# Timezone
# ============================================================
JST = timezone(timedelta(hours=9))


# ============================================================
# Features (MA / gap / ATR / RSI / slope)
# ============================================================
def calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def make_features(df: pd.DataFrame, windows=(5, 21, 75)) -> pd.DataFrame:
    """
    df: index=Date, columns: Open, High, Low, Close
    """
    d = df.copy()

    # MA
    for w in windows:
        d[f"MA_{w}"] = d["Close"].rolling(window=w).mean()

    # gap_ma
    for w in windows:
        d[f"gap_ma_{w}"] = (d["Close"] - d[f"MA_{w}"]) / d[f"MA_{w}"]

    # True Range
    high_low = d["High"] - d["Low"]
    high_prev_close = (d["High"] - d["Close"].shift()).abs()
    low_prev_close = (d["Low"] - d["Close"].shift()).abs()
    d["TR"] = np.maximum.reduce([high_low, high_prev_close, low_prev_close])

    # ATR(14)
    d["ATR_14"] = d["TR"].rolling(14).mean()

    # RSI(14)
    d["RSI_14"] = calc_rsi(d["Close"], period=14)

    # MA slope
    for w in windows:
        d[f"ma_{w}_slope"] = d[f"MA_{w}"].diff()

    return d


# ============================================================
# TwelveData fetch
# ============================================================
def fetch_usdjpy_twelvedata(apikey: str, outputsize: int = 220) -> pd.DataFrame:
    """
    Returns:
      df: index=Date(UTC, tz-aware), columns=Open/High/Low/Close
    """
    td = TDClient(apikey=apikey)
    ts = td.time_series(
        symbol="USD/JPY",
        interval="1day",
        outputsize=outputsize,
        timezone="UTC",
    ).as_pandas()

    # index: datetime, columns: open/high/low/close
    ts = ts.sort_index()
    ts.index = pd.to_datetime(ts.index, utc=True)

    df = ts.rename(columns=str.capitalize).reset_index().rename(columns={"datetime": "Date"})
    df["Date"] = pd.to_datetime(df["Date"], utc=True)
    df = df[["Date", "Open", "High", "Low", "Close"]].copy()
    df = df.set_index("Date").sort_index()
    return df


def drop_unconfirmed_last_bar(df_utc: pd.DataFrame) -> pd.DataFrame:
    """
    Simple guard:
    if last bar is 'today (UTC)' we drop it to avoid partial/unconfirmed bar.
    """
    if df_utc.empty:
        return df_utc
    today_utc = pd.Timestamp.now(tz="UTC").normalize()
    if df_utc.index[-1].normalize() >= today_utc:
        return df_utc.iloc[:-1].copy()
    return df_utc


# ============================================================
# Download stamp (JST date)
# ============================================================
def is_downloaded_today_jst(stamp_path: Path) -> bool:
    today = datetime.now(JST).date().isoformat()
    if not stamp_path.exists():
        return False
    try:
        return stamp_path.read_text(encoding="utf-8").strip() == today
    except Exception:
        return False


def write_today_stamp_jst(stamp_path: Path) -> None:
    stamp_path.parent.mkdir(parents=True, exist_ok=True)
    stamp_path.write_text(datetime.now(JST).date().isoformat(), encoding="utf-8")

def expected_bar_date_jst(now_jst: datetime) -> pd.Timestamp:
    """
    たとえば 2026-03-06 00:10 JST に実行した場合、
    欲しい最新確定バー日は 2026-03-05。
    """
    return pd.Timestamp(now_jst.date() - timedelta(days=1))


def latest_bar_date_jst(df: pd.DataFrame) -> pd.Timestamp | None:
    """
    df.index の最新日時を JST に変換し、その date 部分を返す。
    df は index が DatetimeIndex であることを想定。
    """
    if df.empty:
        return None

    latest_idx = df.index.max()

    # tzなしなら UTC とみなす
    if latest_idx.tzinfo is None:
        latest_idx = latest_idx.tz_localize("UTC")

    latest_jst = latest_idx.astimezone(JST)
    return pd.Timestamp(latest_jst.date())

# ============================================================
# CSV update
# ============================================================
def update_csv(path_csv: Path, df_new_utc: pd.DataFrame) -> pd.DataFrame:
    """
    path_csv: data/scoring/usdjpy_daily.csv
    df_new_utc: tz-aware index (UTC)
    """
    path_csv.parent.mkdir(parents=True, exist_ok=True)

    if path_csv.exists():
        old = pd.read_csv(path_csv, index_col="Date", parse_dates=True)

        # old might be tz-naive; treat as UTC
        if old.index.tz is None:
            old.index = old.index.tz_localize("UTC")

        df_all = pd.concat([old, df_new_utc], axis=0)
        df_all = df_all[~df_all.index.duplicated(keep="last")].sort_index()
    else:
        df_all = df_new_utc.sort_index()

    df_all.to_csv(path_csv)
    return df_all

def upsert_prediction_log(log_path: Path, row: dict) -> None:
    """
    bar_date_jst をキーにして、
    同じ bar_date_jst が既にあれば更新（上書き）、
    なければ追加。
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)

    df_new = pd.DataFrame([row])

    if not log_path.exists():
        df_new.to_csv(log_path, index=False)
        return

    df_old = pd.read_csv(log_path)
    if "bar_date_jst" not in df_old.columns:
        # 旧形式があっても壊さず追記
        df_new.to_csv(log_path, mode="a", header=False, index=False)
        return

    # 同じ bar_date_jst を除外してから追加 = upsert
    df_old = df_old[df_old["bar_date_jst"] != row["bar_date_jst"]]
    df_all = pd.concat([df_old, df_new], axis=0).sort_values(["bar_date_jst", "run_time_jst"])
    df_all.to_csv(log_path, index=False)

def send_slack(webhook_url: str, text: str) -> None:
    payload = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        webhook_url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Slack webhook HTTPError: {e.code} {e.reason}") from e

# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputsize", type=int, default=220, help="bars to fetch (enough for MA75 etc.)")
    parser.add_argument("--force-download", action="store_true", help="download even if already downloaded today JST")
    parser.add_argument("--th-pips", type=float, default=15.0, help="signal threshold (pips)")
    parser.add_argument("--write-log", action="store_true", help="append prediction log to logs/predictions.csv")
    parser.add_argument("--notify", choices=["none", "slack"], default="none")
    parser.add_argument("--notify-on", choices=["always", "trade_only"], default="always")
    args = parser.parse_args()

    # Project root = fx_trade (assumes this file is src/fx_model/scoring.py)
    here = Path(__file__).resolve()
    project_root = here.parents[2]  # scoring.py -> fx_model -> src -> fx_trade

    model_dir = project_root / "models" / "usdjpy"
    data_scoring_dir = project_root / "data" / "scoring"
    logs_dir = project_root / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "rf_usdjpy.joblib"
    cols_path = model_dir / "feature_cols.json"

    csv_path = data_scoring_dir / "usdjpy_daily.csv"
    stamp_path = data_scoring_dir / ".twelvedata_downloaded_jst.txt"

    # 1) Download (skip if already downloaded today JST)
    do_download = args.force_download or (not is_downloaded_today_jst(stamp_path))

    if do_download:
        apikey = os.getenv("TWELVEDATA_API_KEY")
        if not apikey:
            raise RuntimeError("Environment variable TWELVEDATA_API_KEY is not set.")

        df_new = fetch_usdjpy_twelvedata(apikey, outputsize=args.outputsize)
        df_new = drop_unconfirmed_last_bar(df_new)

        df_all = update_csv(csv_path, df_new)

        now_jst_for_download = datetime.now(JST)
        expected_date = expected_bar_date_jst(now_jst_for_download)
        latest_date = latest_bar_date_jst(df_all)

        print(f"[download] updated: {csv_path}")
        print(f"[download] expected latest bar date(JST): {expected_date.date()}")
        print(f"[download] actual   latest bar date(JST): {latest_date.date() if latest_date is not None else 'None'}")

        if latest_date is not None and latest_date >= expected_date:
            write_today_stamp_jst(stamp_path)
            print(f"[download] stamp updated: {stamp_path}")
        else:
            print("[download] stamp NOT updated because expected bar is not available yet")
    else:
        if not csv_path.exists():
            raise RuntimeError(f"CSV not found but stamp says downloaded: {csv_path}")

        df_all = pd.read_csv(csv_path, index_col="Date", parse_dates=True)
        if df_all.index.tz is None:
            df_all.index = df_all.index.tz_localize("UTC")
        df_all = df_all.sort_index()
        print(f"[download] skipped (already downloaded today JST): {csv_path}")

    # 2) Load model + feature columns
    rf = joblib.load(model_path)
    feature_cols = json.load(open(cols_path, "r", encoding="utf-8"))

    # 3) Features & latest scoring row
    df_feat = make_features(df_all)
    last = df_feat.dropna().iloc[-1:]
    X_latest = last[feature_cols]

    pred_pips = float(rf.predict(X_latest)[0])

    bar_dt_utc = last.index[0]
    bar_dt_jst = bar_dt_utc.astimezone(JST)
    now_jst = datetime.now(JST)

    # 4) Signal
    th = float(args.th_pips)
    if pred_pips >= th:
        signal = "BUY"
    elif pred_pips <= -th:
        signal = "SELL"
    else:
        signal = "NO_TRADE"

    print(
        f"[{now_jst.strftime('%Y-%m-%d %H:%M:%S %Z')}] "
        f"bar_date(JST)={bar_dt_jst.date()} pred_pips={pred_pips:.4f} signal={signal} (th={th})"
    )

    # Slack通知
    icon = {"BUY": "🚀", "SELL": "📉", "NO_TRADE": "🟡"}.get(signal, "📌")

    msg = (
        f"{icon} USDJPY Daily Signal\n"
        f"bar_date(JST): {bar_dt_jst.date()}\n"
        f"pred_pips: {pred_pips:.4f}\n"
        f"signal: {signal}\n"
    )

    do_notify = (args.notify_on == "always") or (args.notify_on == "trade_only" and signal != "NO_TRADE")

    if args.notify == "slack" and do_notify:
        webhook = os.getenv("FX_SLACK_WEBHOOK_URL", "")
        send_slack(webhook, msg)

    # 5) Optional log
    if args.write_log:
        log_path = logs_dir / "predictions.csv"
        row = {
            "run_time_jst": now_jst.isoformat(),
            "bar_date_jst": str(bar_dt_jst.date()),
            "pred_pips": pred_pips,
            "signal": signal,
            "th_pips": th,
        }
        upsert_prediction_log(log_path, row)
        print(f"[log] upserted: {log_path}")


if __name__ == "__main__":
    main()