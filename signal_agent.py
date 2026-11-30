#!/usr/bin/env python3
"""
EURJPY / GBPJPY signal agent.
Scans 4H (trend) + 1H (entry) charts and prints BUY / SELL / NO TRADE signals
with entry, stop loss and take profit levels.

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

import pandas as pd
import yfinance as yf

SYMBOLS = {"EURJPY": "EURJPY=X", "GBPJPY": "GBPJPY=X"}
MIN_SCORE = 70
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


def add_indicators(df):
    df = df.copy()
    c = df["Close"]
    df["ema20"], df["ema50"], df["ema200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    df["rsi"] = rsi(c)
    macd = ema(c, 12) - ema(c, 26)
    df["macd_hist"] = macd - ema(macd, 9)
    df["atr"] = atr(df)
    return df


def fetch(ticker):
    df = yf.download(ticker, period="60d", interval="1h", progress=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"No data for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    h4 = df.resample("4h").agg({"Open": "first", "High": "max", "Low": "min", "Close": "last"}).dropna()
    return add_indicators(df.iloc[:-1]), add_indicators(h4)


def analyse(name, ticker):
    h1, h4 = fetch(ticker)
    a, b = h1.iloc[-1], h4.iloc[-1]
    price = a["Close"]

    if b["ema50"] > b["ema200"] and b["Close"] > b["ema200"]:
        bias = "BUY"
    elif b["ema50"] < b["ema200"] and b["Close"] < b["ema200"]:
        bias = "SELL"
    else:
        bias = None

    reasons, score = [], 0
    if bias:
        long = bias == "BUY"
        score += 30
        reasons.append(f"4H trend {'up' if long else 'down'} (EMA50 {'>' if long else '<'} EMA200)")
        checks = [
            (a["ema20"] > a["ema50"] if long else a["ema20"] < a["ema50"], 20, "1H EMA20/50 aligned"),
            (a["macd_hist"] > 0 if long else a["macd_hist"] < 0, 20, "1H MACD momentum aligned"),
            (50 < a["rsi"] < 70 if long else 30 < a["rsi"] < 50, 15, f"1H RSI {a['rsi']:.0f} in momentum zone"),
            (abs(price - a["ema20"]) <= a["atr"], 15, "price near EMA20 (pullback entry)"),
        ]
        for ok, pts, why in checks:
            if ok:
                score += pts
                reasons.append(why)

    signal = bias if bias and score >= MIN_SCORE else "NO TRADE"
    result = {"symbol": name, "signal": signal, "score": score, "price": round(price, 3), "reasons": reasons}
    if signal != "NO TRADE":
        risk = 1.5 * a["atr"]
        d = 1 if signal == "BUY" else -1
        result.update(entry=round(price, 3), stop_loss=round(price - d * risk, 3),
                      tp1=round(price + d * 1.5 * risk, 3), tp2=round(price + d * 3 * risk, 3))
    elif not bias:
        reasons.append("4H trend unclear (price/EMAs mixed) - stay out")
    return result


def fmt(r):
    lines = [f"{r['symbol']}: {r['signal']}  (score {r['score']}/100, price {r['price']})"]
    if "entry" in r:
        lines.append(f"  Entry {r['entry']} | SL {r['stop_loss']} | TP1 {r['tp1']} | TP2 {r['tp2']}")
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
    for name, ticker in SYMBOLS.items():
        try:
            r = analyse(name, ticker)
        except Exception as e:
            print(f"{name}: error - {e}")
            continue
        print(fmt(r))
        if r["signal"] != "NO TRADE" and state.get(name) != r["signal"]:
            telegram("🔔 " + fmt(r))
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
