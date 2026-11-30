#!/usr/bin/env python3
"""
GBPJPY / EURJPY pullback signal agent.

Strategy "pullback + session" (chosen by backtest; see improve.py):
  1. Trend   - BUY:  4H EMA50 > EMA200, price > 4H EMA200 and price > daily EMA50
               SELL: the opposite
  2. Pullback - BUY when 1H RSI < 40 (dip in an uptrend)
                SELL when 1H RSI > 60 (bounce in a downtrend)
  3. Session  - only signals from 1H candles starting 07:00-15:00 London time
  4. News     - skip if any of the last 3 1H candles was a spike (range > 2.5 x ATR)
  5. Exit     - stop loss 1.5 x ATR(1H), one take profit at 1.5R

Backtest (Feb 2024 - Nov 2026, spread included): GBPJPY ~ +0.15R/trade, EURJPY ~ 0R.
EURJPY alerts are therefore marked INFO ONLY. Not proven - forward-test on a demo account.

Usage:
  python signal_agent.py                   # scan once
  python signal_agent.py --loop 15         # rescan every 15 minutes
  python signal_agent.py --test-telegram   # send a test message and exit
Set TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID env vars for Telegram alerts.

DISCLAIMER: educational tool, not financial advice.
"""
import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

# pair -> (Yahoo ticker, tradeable?)
SYMBOLS = {"GBPJPY": ("GBPJPY=X", True), "EURJPY": ("EURJPY=X", False)}
RSI_BUY_BELOW, RSI_SELL_ABOVE = 40, 60
SESSION_HOURS = range(7, 16)  # London time, start hour of the closed 1H candle
SL_ATR, TP_R = 1.5, 1.5
SPIKE_ATR, SPIKE_LOOKBACK = 2.5, 3  # news filter: skip if a 1H candle > 2.5x ATR in the last 3 hours
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".last_signals.json")


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(s, n=14):
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def fetch(ticker):
    df = yf.download(ticker, period="365d", interval="1h", progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"No data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.tz_convert("Europe/London").iloc[:-1]  # drop the candle still forming


def indicators(df):
    """Same calculations as the backtest (backtest.py / improve.py)."""
    c = df["Close"]
    h = df.copy()
    h["rsi"], h["atr"] = rsi(c), atr(df)
    # news proxy: a candle whose range is > SPIKE_ATR x the previous ATR
    spike = (df["High"] - df["Low"]) > SPIKE_ATR * h["atr"].shift(1)
    h["recent_spike"] = spike.rolling(SPIKE_LOOKBACK, min_periods=1).max().astype(bool)
    # 4H EMAs, using the 4H candle in progress at each 1H close
    bucket = df.index.floor("4h")
    h4_close = c.groupby(bucket).last()
    for n in (50, 200):
        prev = ema(h4_close, n).shift(1).reindex(bucket).to_numpy()
        k = 2 / (n + 1)
        h[f"e{n}_4h"] = np.where(np.isnan(prev), c.to_numpy(), c.to_numpy() * k + prev * (1 - k))
    # yesterday's daily EMA50
    d_close = c.resample("1D").last().dropna()
    h["d_ema50"] = ema(d_close, 50).shift(1).reindex(df.index.floor("1D")).to_numpy()
    return h


def analyse(name, ticker, tradeable):
    h = indicators(fetch(ticker))
    a = h.iloc[-1]
    price, ts = a["Close"], h.index[-1]
    up = a["e50_4h"] > a["e200_4h"] and price > a["e200_4h"] and price > a["d_ema50"]
    dn = a["e50_4h"] < a["e200_4h"] and price < a["e200_4h"] and price < a["d_ema50"]
    in_session = ts.hour in SESSION_HOURS
    calm = not a["recent_spike"]

    reasons = [f"Trend: {'UP' if up else 'DOWN' if dn else 'unclear'} (4H EMA50/200 + daily EMA50)",
               f"1H RSI {a['rsi']:.0f}",
               f"Candle {ts:%H:%M} London - {'in' if in_session else 'outside'} London/NY session",
               "No news spike in last 3h" if calm else "News spike in last 3h - standing aside"]
    signal = "NO TRADE"
    if in_session and calm and up and a["rsi"] < RSI_BUY_BELOW:
        signal = "BUY"
        reasons.append(f"Pullback in uptrend (RSI < {RSI_BUY_BELOW})")
    elif in_session and calm and dn and a["rsi"] > RSI_SELL_ABOVE:
        signal = "SELL"
        reasons.append(f"Bounce in downtrend (RSI > {RSI_SELL_ABOVE})")

    result = {"symbol": name, "signal": signal, "price": round(price, 3), "tradeable": tradeable,
              "reasons": reasons}
    if signal != "NO TRADE":
        risk = SL_ATR * a["atr"]
        d = 1 if signal == "BUY" else -1
        result.update(entry=round(price, 3), stop_loss=round(price - d * risk, 3),
                      take_profit=round(price + d * TP_R * risk, 3), risk_pips=round(risk * 100, 1))
    return result


def fmt(r):
    tag = "" if r["tradeable"] else "  [INFO ONLY - no tested edge]"
    lines = [f"{r['symbol']}: {r['signal']}  (price {r['price']}){tag}"]
    if "entry" in r:
        lines.append(f"  Entry {r['entry']} | SL {r['stop_loss']} | TP {r['take_profit']}  "
                     f"(risk {r['risk_pips']} pips)")
    lines += [f"  - {x}" for x in r["reasons"]]
    return "\n".join(lines)


def telegram(text):
    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        print("[telegram] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set - skipping")
        return False
    data = urllib.parse.urlencode({"chat_id": chat, "text": text}).encode()
    try:
        urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage", data, timeout=10)
        return True
    except Exception as e:
        print(f"[telegram error] {e}")
        return False


def load_state():
    try:
        with open(STATE_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def scan():
    state = load_state()
    print(f"\n=== Scan {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC ===")
    for name, (ticker, tradeable) in SYMBOLS.items():
        try:
            r = analyse(name, ticker, tradeable)
        except Exception as e:
            print(f"{name}: error - {e}")
            continue
        print(fmt(r))
        if r["signal"] != "NO TRADE" and state.get(name) != r["signal"]:
            icon = "🔔" if tradeable else "ℹ️"
            telegram(f"{icon} {fmt(r)}\n\nAlready in a {name} trade? Ignore this alert.")
        state[name] = r["signal"]
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--loop", type=int, metavar="MINUTES", help="rescan every N minutes")
    p.add_argument("--test-telegram", action="store_true", help="send a test Telegram message and exit")
    args = p.parse_args()
    if args.test_telegram:
        ok = telegram("✅ Signal agent test: Telegram alerts are working.")
        print("Telegram test sent" if ok else "Telegram test FAILED")
        sys.exit(0 if ok else 1)
    scan()
    while args.loop:
        time.sleep(args.loop * 60)
        scan()
