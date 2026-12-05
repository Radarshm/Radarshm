#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
US Stock Buy-Setup Scanner  (ماسح صفقات الأسهم الأمريكية)
=========================================================
يعمل 24/7 طوال الأسبوع ويبحث عن فرص شراء محتملة اعتماداً على:
  - الاتجاه (EMA 20/50/200, ADX, +DI/-DI, Stage 2)
  - الزخم (RSI, MACD, Stochastic)
  - السيولة وحجم التداول (Volume surge, OBV, Up/Down volume)
  - كسر القمم (Donchian 20/55, قمة 52 أسبوع, Bollinger Squeeze, Gap&Go)
  - الشموع اليابانية (Engulfing, Hammer, Morning Star, Soldiers ... وعكسها للخصم)
  - القوة النسبية مقابل SPY + فلتر اتجاه السوق
  - تأكيد فريم الساعة (Multi-Timeframe)
  - خطة صفقة: دخول، وقف خسارة (ATR)، أهداف، وحجم المركز

تشغيل:
  pip install yfinance pandas numpy requests lxml
  python stock_scanner.py                 # تشغيل مستمر 24/7
  python stock_scanner.py --once          # مسح واحد
  python stock_scanner.py --demo --once   # اختبار ببيانات وهمية بدون إنترنت

تنبيه: هذه أداة تحليل وليست نصيحة استثمارية. لا توجد إشارة مضمونة.
"""
import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from io import StringIO
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY = ZoneInfo("America/New_York")
STATE_FILE = "scanner_state.json"
LOG_CSV = "signals_log.csv"
UNIVERSE_CACHE = "universe_cache.json"

FALLBACK_UNIVERSE = (
    "AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO AMD NFLX CRM ORCL ADBE INTC QCOM "
    "MU AMAT LRCX PANW CRWD SNOW SHOP UBER ABNB PYPL SQ COIN PLTR JPM BAC GS MS "
    "V MA UNH LLY JNJ ABBV MRK PFE COST WMT HD LOW NKE MCD SBUX DIS XOM CVX COP "
    "CAT DE BA GE HON LMT RTX UPS FDX"
).split()

log = logging.getLogger("scanner")
_HEARTBEAT_SENT = False


# ----------------------------------------------------------------------------
# المؤشرات الفنية
# ----------------------------------------------------------------------------
def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    delta = close.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def true_range(df):
    pc = df["Close"].shift(1)
    return pd.concat(
        [df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1
    ).max(axis=1)


def add_indicators(df):
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]

    d["ema20"], d["ema50"], d["ema200"] = ema(c, 20), ema(c, 50), ema(c, 200)
    d["rsi"] = rsi(c, 14)

    # MACD
    d["macd"] = ema(c, 12) - ema(c, 26)
    d["macd_sig"] = ema(d["macd"], 9)
    d["macd_hist"] = d["macd"] - d["macd_sig"]

    # ATR / ADX / DI
    d["atr"] = true_range(d).ewm(alpha=1 / 14, adjust=False).mean()
    up_move, dn_move = h.diff(), -l.diff()
    plus_dm = pd.Series(np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0), index=d.index)
    minus_dm = pd.Series(np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0), index=d.index)
    d["pdi"] = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False).mean() / d["atr"]
    d["mdi"] = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False).mean() / d["atr"]
    dx = 100 * (d["pdi"] - d["mdi"]).abs() / (d["pdi"] + d["mdi"]).replace(0, np.nan)
    d["adx"] = dx.ewm(alpha=1 / 14, adjust=False).mean()

    # Bollinger
    d["bb_mid"] = c.rolling(20).mean()
    sd = c.rolling(20).std()
    d["bb_up"], d["bb_lo"] = d["bb_mid"] + 2 * sd, d["bb_mid"] - 2 * sd
    d["bbw"] = (d["bb_up"] - d["bb_lo"]) / d["bb_mid"]

    # Stochastic
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    d["stk"] = 100 * (c - ll) / (hh - ll).replace(0, np.nan)
    d["std"] = d["stk"].rolling(3).mean()

    # OBV
    d["obv"] = (np.sign(c.diff().fillna(0)) * v).cumsum()
    d["obv_ema"] = ema(d["obv"], 20)

    # قمم سابقة (بدون الشمعة الحالية)
    d["hh20"] = h.shift(1).rolling(20).max()
    d["hh55"] = h.shift(1).rolling(55).max()
    d["hh252"] = h.shift(1).rolling(252, min_periods=120).max()
    d["vol_avg20"] = v.shift(1).rolling(20).mean()
    return d


# ----------------------------------------------------------------------------
# الشموع اليابانية
# ----------------------------------------------------------------------------
def candle_patterns(d):
    """يرجع (قائمة صعودية, قائمة هبوطية) كل عنصر (الاسم, الوزن)."""
    o, h, l, c = (d[x].values for x in ("Open", "High", "Low", "Close"))
    atr = float(d["atr"].iloc[-1])
    ema20 = float(d["ema20"].iloc[-1])

    def parts(i):
        body = abs(c[i] - o[i])
        rng = h[i] - l[i]
        return body, rng, h[i] - max(o[i], c[i]), min(o[i], c[i]) - l[i]

    green = lambda i: c[i] > o[i]
    red = lambda i: c[i] < o[i]
    b0, r0, u0, w0 = parts(-1)
    b1, r1, u1, w1 = parts(-2)
    b2, r2, u2, w2 = parts(-3)
    down = c[-1] < ema20 or c[-1] < c[-6]
    up = c[-1] > ema20 and c[-1] > c[-6]
    bull, bear = [], []

    if r0 > 0 and b0 > 0 and w0 >= 2 * b0 and u0 <= 0.35 * b0 and (c[-1] - l[-1]) / r0 >= 0.6 and down:
        bull.append(("Hammer مطرقة", 8))
    if r0 > 0 and b0 <= 0.1 * r0 and w0 >= 0.6 * r0 and u0 <= 0.1 * r0 and down:
        bull.append(("Dragonfly Doji", 6))
    if red(-2) and green(-1) and o[-1] <= c[-2] and c[-1] >= o[-2] and b0 > b1:
        bull.append(("Bullish Engulfing ابتلاع صعودي", 10 if down else 6))
    if red(-2) and b1 >= 0.6 * atr and green(-1) and o[-1] < c[-2] and (o[-2] + c[-2]) / 2 < c[-1] < o[-2]:
        bull.append(("Piercing Line", 7))
    if red(-3) and b2 >= 0.6 * atr and b1 <= 0.3 * b2 and green(-1) and c[-1] > (o[-3] + c[-3]) / 2:
        bull.append(("Morning Star نجمة الصباح", 10))
    if (green(-1) and green(-2) and green(-3) and c[-1] > c[-2] > c[-3]
            and o[-3] < o[-2] < c[-3] and o[-2] < o[-1] < c[-2]
            and u0 <= 0.4 * b0 and u1 <= 0.4 * b1 and u2 <= 0.4 * b2):
        bull.append(("Three White Soldiers", 10))
    if red(-2) and b1 >= 0.8 * atr and green(-1) and o[-1] > c[-2] and c[-1] < o[-2] and b0 < 0.6 * b1 and down:
        bull.append(("Bullish Harami", 5))
    if green(-1) and r0 > 0 and b0 >= 0.9 * r0 and r0 >= 1.2 * atr:
        bull.append(("Bullish Marubozu", 6))
    if red(-2) and green(-1) and abs(l[-1] - l[-2]) <= 0.1 * atr and down:
        bull.append(("Tweezer Bottom", 5))

    # أنماط هبوطية (تخصم من الدرجة)
    if r0 > 0 and b0 > 0 and u0 >= 2 * b0 and w0 <= 0.35 * b0 and up:
        bear.append(("Shooting Star", 8))
    if green(-2) and red(-1) and o[-1] >= c[-2] and c[-1] <= o[-2] and b0 > b1:
        bear.append(("Bearish Engulfing", 10 if up else 5))
    if green(-2) and b1 >= 0.6 * atr and red(-1) and o[-1] > c[-2] and o[-2] < c[-1] < (o[-2] + c[-2]) / 2:
        bear.append(("Dark Cloud Cover", 7))
    if green(-3) and b2 >= 0.6 * atr and b1 <= 0.3 * b2 and red(-1) and c[-1] < (o[-3] + c[-3]) / 2:
        bear.append(("Evening Star", 10))
    if (red(-1) and red(-2) and red(-3) and c[-1] < c[-2] < c[-3]
            and c[-3] < o[-2] < o[-3] and c[-2] < o[-1] < o[-2]):
        bear.append(("Three Black Crows", 10))
    return bull, bear


# ----------------------------------------------------------------------------
# التحليل الرئيسي لسهم واحد
# ----------------------------------------------------------------------------
def analyze(df, vol_scale=1.0, min_bars=215):
    if df is None or len(df) < min_bars:
        return None
    d = add_indicators(df)
    x, p = d.iloc[-1], d.iloc[-2]
    if any(pd.isna(x[k]) for k in ("ema200", "atr", "rsi", "vol_avg20", "macd_hist")) or x["atr"] <= 0:
        return None

    close, high, low, opn = float(x["Close"]), float(x["High"]), float(x["Low"]), float(x["Open"])
    atr = float(x["atr"])
    vol_ratio = float(x["Volume"]) * vol_scale / float(x["vol_avg20"]) if x["vol_avg20"] > 0 else 0.0
    rng = high - low
    close_loc = (close - low) / rng if rng > 0 else 0.5

    # ---- اتجاه ----
    slope200 = float(d["ema200"].iloc[-1] - d["ema200"].iloc[-21])
    t = 0
    t += 5 if close > x["ema200"] else 0
    t += 5 if close > x["ema50"] else 0
    t += 5 if x["ema20"] > x["ema50"] > x["ema200"] else 0
    t += 4 if slope200 > 0 else 0
    t += 6 if (x["adx"] >= 20 and x["pdi"] > x["mdi"]) else 0
    trend = min(t, 25)

    # ---- زخم ----
    m = 0
    if 50 <= x["rsi"] <= 75:
        m += 6
    elif 40 <= x["rsi"] < 50 and x["rsi"] > p["rsi"]:
        m += 3
    m += 4 if x["macd_hist"] > 0 else 0
    m += 3 if x["macd_hist"] > p["macd_hist"] else 0
    cross = any(d["macd"].iloc[-i] > d["macd_sig"].iloc[-i] and d["macd"].iloc[-i - 1] <= d["macd_sig"].iloc[-i - 1]
                for i in (1, 2, 3))
    m += 4 if cross else 0
    stoch_up = (x["stk"] > x["std"] and p["stk"] <= p["std"] and min(d["stk"].iloc[-4:]) < 30)
    m += 3 if stoch_up else 0
    momentum = min(m, 20)

    # ---- حجم ----
    v = 0
    v += 15 if vol_ratio >= 2.5 else 10 if vol_ratio >= 1.5 else 5 if vol_ratio >= 1.2 else 0
    v += 4 if x["obv"] > x["obv_ema"] else 0
    last20 = d.iloc[-20:]
    up_vol = last20.loc[last20["Close"] > last20["Open"], "Volume"].sum()
    dn_vol = last20.loc[last20["Close"] <= last20["Open"], "Volume"].sum()
    ud = up_vol / dn_vol if dn_vol > 0 else 3.0
    v += 6 if ud > 1.2 else 0
    volume = min(v, 25)

    # ---- هيكل وكسر القمم ----
    breakout20 = bool(pd.notna(x["hh20"]) and close > x["hh20"])
    breakout55 = bool(pd.notna(x["hh55"]) and close > x["hh55"])
    new_high_52 = bool(pd.notna(x["hh252"]) and close > x["hh252"])
    near_high_52 = bool(pd.notna(x["hh252"]) and close >= 0.97 * x["hh252"])
    bbw_hist = d["bbw"].iloc[-125:-1].dropna()
    squeeze = bool(len(bbw_hist) > 50 and d["bbw"].iloc[-6:-1].min() <= bbw_hist.quantile(0.2))
    s = 0
    s += 8 if breakout20 else 0
    s += 3 if breakout55 else 0
    s += 8 if new_high_52 else 5 if near_high_52 else 0
    s += 4 if squeeze else 0
    s += 3 if close_loc >= 0.75 else 0
    structure = min(s, 20)

    # ---- شموع ----
    bull, bear = candle_patterns(d)
    patterns = min(sum(w for _, w in bull), 15)
    bear_pen = min(sum(w for _, w in bear), 15)

    # ---- السيناريوهات (Setups) ----
    setups = []
    in_uptrend = x["ema20"] > x["ema50"] > x["ema200"]
    if breakout20 and vol_ratio >= 1.5 and close_loc >= 0.7 and close > x["ema50"]:
        setups.append("Breakout+Volume كسر قمة 20 يوم بحجم")
    if new_high_52 and vol_ratio >= 1.2:
        setups.append("52W-High Breakout قمة 52 أسبوع")
    if (in_uptrend and low <= x["ema20"] * 1.005 and close > x["ema20"]
            and (bull or x["rsi"] > p["rsi"]) and x["rsi"] < 65):
        setups.append("Pullback-to-EMA20 ارتداد في اتجاه صاعد")
    if squeeze and (close > x["bb_up"] or breakout20) and vol_ratio >= 1.2:
        setups.append("Squeeze Breakout انفجار بعد ضيق")
    if cross and x["macd_hist"] > 0 and close > x["ema50"] and vol_ratio >= 1.2:
        setups.append("MACD Cross+Volume")
    if p["rsi"] < 35 and x["rsi"] > p["rsi"] and bull and close > p["High"]:
        setups.append("Oversold Reversal انعكاس من تشبع بيعي")
    if (d["ema50"].iloc[-1] > d["ema200"].iloc[-1]) and any(
            d["ema50"].iloc[-i] > d["ema200"].iloc[-i] and d["ema50"].iloc[-i - 1] <= d["ema200"].iloc[-i - 1]
            for i in (1, 2, 3)):
        setups.append("Golden Cross")
    if opn > p["High"] * 1.02 and vol_ratio >= 2 and close_loc >= 0.7 and close > opn:
        setups.append("Gap & Go فجوة صعودية بحجم")

    # ---- عقوبات ----
    pen = bear_pen
    pen += 10 if close < x["ema200"] else 0
    pen += 8 if x["rsi"] > 80 else 0
    ext = (close - x["ema20"]) / atr
    pen += 8 if ext > 3.5 else 0
    pen += 3 if x["adx"] < 15 else 0

    score = trend + momentum + volume + structure + patterns - pen

    # ---- خطة الصفقة ----
    stop = float(d["Low"].iloc[-3:].min()) - 0.25 * atr
    stop = max(stop, close - 3 * atr)
    entry = max(close, high)            # شراء عند تجاوز قمة شمعة الإشارة
    risk = entry - stop
    if risk <= 0:
        return None
    hh252 = float(x["hh252"]) if pd.notna(x["hh252"]) else float(d["High"].iloc[-120:].max())
    rr_room = (hh252 - entry) / risk if hh252 > entry else 3.0

    return {
        "price": close, "score": float(score), "trend": trend, "momentum": momentum,
        "volume": volume, "structure": structure, "patterns": patterns, "penalty": pen,
        "vol_ratio": vol_ratio, "rsi": float(x["rsi"]), "adx": float(x["adx"]),
        "atr": atr, "atr_pct": atr / close * 100,
        "dollar_vol": float(d["Close"].iloc[-20:].mean() * d["Volume"].iloc[-20:].mean()),
        "setups": setups, "bull_patterns": [n for n, _ in bull], "bear_patterns": [n for n, _ in bear],
        "entry": entry, "stop": stop, "risk": risk, "max_buy": entry + 0.5 * atr,
        "t1": entry + 2 * risk, "t2": entry + 3 * risk, "rr_room": rr_room,
        "ret63": float(close / d["Close"].iloc[-64] - 1) if len(d) > 70 else 0.0,
        "new_high_52": new_high_52,
    }


def mtf_confirm(df1h):
    """تأكيد فريم الساعة: اتجاه صاعد + زخم."""
    if df1h is None or len(df1h) < 60:
        return False
    d = add_indicators(df1h)
    x = d.iloc[-1]
    return bool(x["Close"] > x["ema20"] > x["ema50"] and x["rsi"] > 50 and x["macd_hist"] > 0)


def market_regime(spy_df):
    if spy_df is None or len(spy_df) < 215:
        return {"bull": True, "text": "غير معروف", "ret63": 0.0}
    d = add_indicators(spy_df)
    x = d.iloc[-1]
    bull = bool(x["Close"] > x["ema200"] and x["ema50"] > x["ema200"])
    ret63 = float(x["Close"] / d["Close"].iloc[-64] - 1)
    return {"bull": bull, "ret63": ret63,
            "text": "صاعد ✅ (SPY فوق EMA200)" if bull else "ضعيف ⚠️ (SPY تحت EMA200) - تُخصم 10 نقاط"}


def grade(score):
    return "A+" if score >= 85 else "A" if score >= 75 else "B" if score >= 65 else "C"


# ----------------------------------------------------------------------------
# مصادر البيانات
# ----------------------------------------------------------------------------
def yf_fetch(tickers, period="2y", interval="1d", prepost=False, chunk=100):
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        try:
            data = yf.download(part, period=period, interval=interval, group_by="ticker",
                               auto_adjust=True, progress=False, threads=True, prepost=prepost)
        except Exception as e:  # noqa
            log.warning("فشل تحميل الدفعة %s: %s", i, e)
            continue
        if data is None or data.empty:
            continue
        for t in part:
            try:
                df = data[t] if isinstance(data.columns, pd.MultiIndex) else data
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
                if len(df):
                    out[t] = df
            except Exception:
                continue
    return out


def demo_fetch(tickers, period="2y", interval="1d", **_):
    """بيانات وهمية للاختبار دون إنترنت. بعض الأسهم يُهندس لها كسر قمة بحجم عالٍ."""
    if interval != "1d":
        return {}
    rng = np.random.default_rng(42)
    idx = pd.bdate_range(end=datetime.now().date(), periods=320)
    out = {}
    for k, t in enumerate(tickers):
        n = len(idx)
        drift = 0.0006 if k % 3 else -0.0004
        r = rng.normal(drift, 0.014, n)
        price = 50 * np.exp(np.cumsum(r))
        vol = rng.integers(2_000_000, 4_000_000, n).astype(float)
        if t.startswith("BRK") or k % 4 == 0:   # أسهم "جاهزة للكسر"
            price[-30:-1] = price[-31] * (1 + rng.normal(0, 0.003, 29))   # تماسك ضيق
            price[-1] = price[-2] * 1.045
            vol[-1] = vol[-21:-1].mean() * 3.2
        o = np.r_[price[0], price[:-1]] * (1 + rng.normal(0, 0.002, n))
        h = np.maximum(o, price) * (1 + np.abs(rng.normal(0, 0.004, n)))
        l = np.minimum(o, price) * (1 - np.abs(rng.normal(0, 0.004, n)))
        out[t] = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": price, "Volume": vol}, index=idx)
    return out


def get_universe(tickers_file=None, demo=False):
    if tickers_file and os.path.exists(tickers_file):
        with open(tickers_file) as f:
            return sorted({s.strip().upper().replace(".", "-") for s in f.read().replace(",", "\n").split() if s.strip()})
    if demo:
        return [f"DEMO{i:02d}" for i in range(40)] + ["SPY"]
    if os.path.exists(UNIVERSE_CACHE):
        try:
            c = json.load(open(UNIVERSE_CACHE))
            if time.time() - c["ts"] < 7 * 86400 and len(c["tickers"]) > 100:
                return c["tickers"]
        except Exception:
            pass
    tickers = set()
    try:
        import requests
        hdr = {"User-Agent": "Mozilla/5.0"}
        for url, col in (("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "Symbol"),
                         ("https://en.wikipedia.org/wiki/Nasdaq-100", "Ticker"),
                         ("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", "Symbol")):
            try:
                html = requests.get(url, headers=hdr, timeout=20).text
                for tb in pd.read_html(StringIO(html)):
                    if col in tb.columns:
                        tickers |= set(tb[col].astype(str).str.upper().str.replace(".", "-", regex=False))
                        break
            except Exception as e:  # noqa
                log.warning("تعذّر جلب قائمة من %s: %s", url, e)
    except ImportError:
        pass
    tickers = sorted(t for t in tickers if t.replace("-", "").isalpha() and len(t) <= 6)
    if len(tickers) < 100:
        log.warning("استخدام القائمة الاحتياطية الصغيرة. أضف --tickers-file لقائمتك.")
        return FALLBACK_UNIVERSE
    json.dump({"ts": time.time(), "tickers": tickers}, open(UNIVERSE_CACHE, "w"))
    return tickers


# ----------------------------------------------------------------------------
# السوق والجدولة
# ----------------------------------------------------------------------------
def market_phase(now=None):
    now = now or datetime.now(NY)
    if now.weekday() >= 5:
        return "weekend"
    hm = now.hour * 60 + now.minute
    if 570 <= hm < 960:
        return "open"
    if 240 <= hm < 570:
        return "premarket"
    if 960 <= hm < 1200:
        return "afterhours"
    return "overnight"


def session_fraction(now=None):
    now = now or datetime.now(NY)
    mins = now.hour * 60 + now.minute - 570
    return min(max(mins / 390, 0.05), 1.0)


def sleep_seconds(phase, args):
    return {"open": args.interval * 60, "premarket": 900, "afterhours": 900,
            "overnight": 3600, "weekend": 4 * 3600}[phase]


# ----------------------------------------------------------------------------
# المسح
# ----------------------------------------------------------------------------
def scan_once(universe, args, fetch):
    now = datetime.now(NY)
    phase = market_phase(now)
    log.info("بدء مسح | %s | مرحلة السوق: %s | %d سهم", now.strftime("%Y-%m-%d %H:%M ET"), phase, len(universe))

    spy = fetch(["SPY"], period="2y", interval="1d").get("SPY")
    regime = market_regime(spy)
    log.info("حالة السوق: %s", regime["text"])

    data = fetch([t for t in universe if t != "SPY"], period="2y", interval="1d")
    scale = 1.0
    if phase == "open":   # تعويض الحجم الجزئي للجلسة الحالية
        scale = 1.0 / session_fraction(now)

    results = []
    for t, df in data.items():
        try:
            r = analyze(df, vol_scale=scale if str(df.index[-1].date()) == str(now.date()) else 1.0)
        except Exception as e:  # noqa
            log.debug("خطأ تحليل %s: %s", t, e)
            continue
        if not r:
            continue
        if r["price"] < args.min_price or r["dollar_vol"] < args.min_dollar_vol:
            continue
        r["ticker"] = t
        results.append(r)
    if not results:
        log.warning("لا توجد نتائج صالحة (تحقق من الاتصال/البيانات).")
        return []

    # القوة النسبية مقابل بقية السوق وSPY
    rets = pd.Series({r["ticker"]: r["ret63"] for r in results})
    pct = rets.rank(pct=True)
    for r in results:
        rs = pct[r["ticker"]]
        r["rs_pct"] = float(rs * 100)
        r["score"] += 5 if rs >= 0.8 else -5 if rs < 0.3 else 0
        r["score"] += 2 if r["ret63"] > regime["ret63"] else 0
        if not regime["bull"]:
            r["score"] -= 10

    # تأكيد فريم الساعة للمرشحين
    cands = [r for r in results if r["score"] >= args.min_score - 10 and r["setups"]]
    cands.sort(key=lambda r: -r["score"])
    cands = cands[:args.mtf_limit]
    if cands:
        h1 = fetch([r["ticker"] for r in cands], period="60d", interval="1h", prepost=False)
        for r in cands:
            r["mtf"] = mtf_confirm(h1.get(r["ticker"]))
            if r["mtf"]:
                r["score"] += 5
    for r in results:
        r.setdefault("mtf", False)
        r["score"] = float(min(max(r["score"], 0), 100))
        r["grade"] = grade(r["score"])
        r["confirmed"] = bool(r["score"] >= args.min_score and r["setups"]
                              and r["vol_ratio"] >= 1.2 and (r["rr_room"] >= 1.5 or r["new_high_52"]))
        r["shares"] = int((args.account * args.risk / 100) / r["risk"]) if r["risk"] > 0 else 0

    hits = sorted((r for r in results if r["confirmed"]), key=lambda r: -r["score"])
    report(hits, results, regime, now, args, phase)
    return hits


def fmt_signal(r):
    return (
        f"{r['ticker']}  [{r['grade']}] {r['score']:.0f}/100  ${r['price']:.2f}\n"
        f"  السيناريو: {' | '.join(r['setups'])}\n"
        f"  حجم x{r['vol_ratio']:.1f} | RSI {r['rsi']:.0f} | ADX {r['adx']:.0f} | RS {r['rs_pct']:.0f}% | "
        f"فريم الساعة {'✓' if r['mtf'] else '-'}\n"
        f"  شموع: {', '.join(r['bull_patterns']) or '-'}"
        + (f" | تحذير: {', '.join(r['bear_patterns'])}" if r["bear_patterns"] else "") + "\n"
        f"  دخول > {r['entry']:.2f} | أقصى سعر للشراء {r['max_buy']:.2f} (فوقه الصفقة فاتت) | "
        f"وقف {r['stop']:.2f} (-{r['risk'] / r['entry'] * 100:.1f}%)\n"
        f"  هدف1 {r['t1']:.2f} | هدف2 {r['t2']:.2f} | كمية ~{r['shares']} سهم"
    )


def report(hits, results, regime, now, args, phase):
    print("\n" + "=" * 78)
    print(f" {now.strftime('%Y-%m-%d %H:%M ET')} | السوق: {regime['text']} | محلَّل: {len(results)} | إشارات: {len(hits)}")
    print("=" * 78)
    for r in hits[:args.top]:
        print(fmt_signal(r))
        print("-" * 78)
    if not hits:
        print(" لا توجد صفقات مؤكدة الآن. عدم وجود صفقة قرار صحيح أيضاً.")

    # سجل CSV
    new_file = not os.path.exists(LOG_CSV)
    with open(LOG_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["time", "ticker", "grade", "score", "price", "entry", "stop", "t1", "t2",
                        "vol_ratio", "rsi", "setups", "patterns"])
        for r in hits:
            w.writerow([now.isoformat(), r["ticker"], r["grade"], f"{r['score']:.0f}", f"{r['price']:.2f}",
                        f"{r['entry']:.2f}", f"{r['stop']:.2f}", f"{r['t1']:.2f}", f"{r['t2']:.2f}",
                        f"{r['vol_ratio']:.1f}", f"{r['rsi']:.0f}", ";".join(r["setups"]),
                        ";".join(r["bull_patterns"])])

    global _HEARTBEAT_SENT
    if args.telegram and not _HEARTBEAT_SENT:
        _HEARTBEAT_SENT = True
        send_telegram(f"✅ الأداة تعمل\nمحلَّل: {len(results)} سهم\nالسوق: {regime['text']}\n"
                      f"صفقات مؤكدة الآن: {len(hits)}\nمرحلة السوق: {phase}")
    track_and_alert(hits, results, now, args, phase)


def load_state():
    st = {}
    if os.path.exists(STATE_FILE):
        try:
            st = json.load(open(STATE_FILE))
        except Exception:
            st = {}
    for k in ("sent", "active", "watch"):
        if not isinstance(st.get(k), dict):
            st[k] = {}
    return st


def track_and_alert(hits, results, now, args, phase):
    """تنبيهات الصفقات الجديدة + متابعتها: تفعّلت / فاتت / أُلغيت / هدف / وقف + قائمة المراقبة."""
    st = load_state()
    today = now.strftime("%Y-%m-%d")
    st["sent"] = {k: v for k, v in st["sent"].items() if v == today}
    st["watch"] = {k: v for k, v in st["watch"].items() if v == today}
    prices = {r["ticker"]: r["price"] for r in results}
    msgs = []

    # --- متابعة الصفقات المنبَّه عنها سابقاً ---
    for t, a in list(st["active"].items()):
        age = (now.date() - datetime.strptime(a["date"], "%Y-%m-%d").date()).days
        p = prices.get(t)
        if age > 3:
            st["active"].pop(t)
            continue
        if p is None:
            continue
        if a["status"] == "waiting":
            if p > a["max_buy"]:
                msgs.append(f"⛔ فاتت الصفقة: {t}\n  السعر الآن {p:.2f} تجاوز أقصى سعر للشراء "
                            f"{a['max_buy']:.2f}. لا تطارده. انتظر ارتداداً أو إشارة جديدة.")
                st["active"].pop(t)
            elif p <= a["stop"]:
                msgs.append(f"❌ أُلغيت الإشارة: {t}\n  السعر {p:.2f} كسر مستوى الوقف {a['stop']:.2f} قبل الدخول.")
                st["active"].pop(t)
            elif p >= a["entry"]:
                msgs.append(f"✅ تفعّلت الصفقة: {t}\n  السعر {p:.2f} فوق الدخول {a['entry']:.2f} "
                            f"وما زال داخل منطقة الشراء حتى {a['max_buy']:.2f}.")
                a["status"] = "triggered"
        elif a["status"] == "triggered":
            if p <= a["stop"]:
                msgs.append(f"🛑 ضُرب وقف الخسارة: {t} عند {p:.2f} (وقف {a['stop']:.2f}).")
                st["active"].pop(t)
            elif p >= a["t1"]:
                msgs.append(f"🎯 تحقق الهدف الأول: {t} عند {p:.2f}. فكّر بجني جزء ونقل الوقف لسعر الدخول.")
                st["active"].pop(t)

    # --- صفقات جديدة قوية ---
    fresh = []
    for r in hits:
        key = f"{r['ticker']}:{r['setups'][0][:12]}"
        if r["grade"] in ("A+", "A") and key not in st["sent"] and r["ticker"] not in st["active"]:
            st["sent"][key] = today
            st["active"][r["ticker"]] = {"entry": r["entry"], "stop": r["stop"], "max_buy": r["max_buy"],
                                         "t1": r["t1"], "date": today, "status": "waiting"}
            fresh.append(r)
    if fresh:
        msgs.insert(0, "🚨 صفقات جديدة\n\n" + "\n\n".join(fmt_signal(r) for r in fresh[:8]))

    # --- قائمة المراقبة (قبل الافتتاح / بعد الإغلاق / نهاية الأسبوع) مرة لكل مرحلة ---
    wkey = f"{today}:{phase}"
    if phase in ("premarket", "afterhours", "weekend") and wkey not in st["watch"] and hits:
        title = {"premarket": "قبل الافتتاح", "afterhours": "بعد الإغلاق", "weekend": "نهاية الأسبوع"}[phase]
        lines = [f"📋 قائمة المراقبة ({title}) - ضع أوامر شراء معلقة عند سعر الدخول مع الوقف"]
        for r in hits[:8]:
            lines.append(f"{r['ticker']} [{r['grade']}] اشترِ فوق {r['entry']:.2f} | أقصى شراء {r['max_buy']:.2f} "
                         f"| وقف {r['stop']:.2f} | هدف {r['t1']:.2f}")
        msgs.append("\n".join(lines))
        st["watch"][wkey] = today

    json.dump(st, open(STATE_FILE, "w"))
    for m in msgs:
        print("\n" + m)
    if msgs and args.telegram:
        send_telegram("\n\n".join(msgs))


def send_telegram(text):
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        log.warning("TELEGRAM_TOKEN / TELEGRAM_CHAT_ID غير مضبوطين.")
        return
    try:
        import requests
        requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                      data={"chat_id": chat, "text": text[:4000]}, timeout=15)
    except Exception as e:  # noqa
        log.warning("فشل إرسال تيليجرام: %s", e)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="ماسح صفقات الأسهم الأمريكية 24/7")
    ap.add_argument("--once", action="store_true", help="مسح واحد ثم خروج")
    ap.add_argument("--demo", action="store_true", help="بيانات وهمية للاختبار")
    ap.add_argument("--tickers-file", help="ملف رموز (سطر أو فاصلة)")
    ap.add_argument("--min-score", type=float, default=70)
    ap.add_argument("--min-price", type=float, default=5)
    ap.add_argument("--min-dollar-vol", type=float, default=20_000_000, help="حد أدنى لسيولة التداول اليومية بالدولار")
    ap.add_argument("--interval", type=int, default=5, help="دقائق بين المسحات أثناء الجلسة")
    ap.add_argument("--mtf-limit", type=int, default=40)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--account", type=float, default=10000, help="حجم الحساب لحساب الكمية")
    ap.add_argument("--risk", type=float, default=1.0, help="نسبة المخاطرة %% من الحساب لكل صفقة")
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    fetch = demo_fetch if args.demo else yf_fetch
    if not args.demo:
        try:
            import yfinance  # noqa
        except ImportError:
            sys.exit("ثبّت المتطلبات: pip install yfinance pandas numpy requests lxml")
    universe = get_universe(args.tickers_file, args.demo)

    last_weekend_scan = None
    while True:
        phase = market_phase()
        try:
            if phase == "weekend":
                key = datetime.now(NY).strftime("%Y-%W")
                if last_weekend_scan != key or args.once:   # مسح واحد في نهاية الأسبوع لقائمة المراقبة
                    scan_once(universe, args, fetch)
                    last_weekend_scan = key
            else:
                scan_once(universe, args, fetch)
        except KeyboardInterrupt:
            break
        except Exception as e:  # لا نوقف الأداة أبداً بسبب خطأ عابر
            log.exception("خطأ أثناء المسح: %s", e)
        if args.once:
            break
        s = sleep_seconds(market_phase(), args)
        log.info("نوم %d دقيقة...", s // 60)
        try:
            time.sleep(s)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    main()
