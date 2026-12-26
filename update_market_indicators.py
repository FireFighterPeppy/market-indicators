import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from io import StringIO

import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ==========================================
# CONFIGURATION
# ==========================================
LOOKBACK_DAYS = 540          # ~18 months downloaded so 200-DMA & 1Y charts have full history
OUTPUT_DAYS = 260            # ~1 trading year exported to dashboard
EMA_SPAN = 5                 # Smoothing applied to raw Longs% / Avoids%
WEIGHTS_CACHE_FILE = "sp500_weights_cache.json"
WEIGHTS_CACHE_TTL_DAYS = 7   # Refresh market-cap weights weekly
OUTPUT_JSON = "market_data.json"
DASHBOARD_HTML = "market_indicators_dashboard.html"


def get_sp500_tickers() -> list[str]:
    """Fetch current S&P 500 constituents from Wikipedia and normalize for Yahoo Finance."""
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(url, headers=headers, timeout=15)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    tickers = tables[0]["Symbol"].astype(str).str.strip().tolist()
    # Yahoo Finance uses hyphens instead of dots (e.g., BRK.B -> BRK-B)
    return sorted(list({t.replace(".", "-") for t in tickers}))


# Companies with two listed share classes. Yahoo reports a company-level cap
# for each listing, so each listing gets half to avoid counting it twice.
DUAL_CLASS_PAIRS = [("GOOG", "GOOGL"), ("FOX", "FOXA"), ("NWS", "NWSA")]


def normalize_weights(caps: dict) -> pd.Series:
    s = pd.Series(caps, dtype=float)
    for a, b in DUAL_CLASS_PAIRS:
        if a in s.index and b in s.index:
            s[[a, b]] = s[[a, b]] / 2
    return s / s.sum()


def get_market_cap_weights(tickers: list[str]) -> pd.Series:
    """Fetch and cache market caps for cap-weighted (VOO) breadth calculations."""
    old_caps = {}
    if os.path.exists(WEIGHTS_CACHE_FILE):
        with open(WEIGHTS_CACHE_FILE, "r", encoding="utf-8") as f:
            cached = json.load(f)
        # The fetch date is stored inside the file: a git checkout resets file times.
        old_caps = cached.get("caps", cached)
        fetched = cached.get("fetched")
        missing = set(tickers) - set(old_caps)
        if fetched and len(old_caps) > 450 and len(missing) <= 5:
            age = datetime.now() - datetime.strptime(fetched, "%Y-%m-%d")
            if age < timedelta(days=WEIGHTS_CACHE_TTL_DAYS):
                print(f"Loaded {len(old_caps)} cached market-cap weights from {fetched}.")
                return normalize_weights(old_caps)

    print("Fetching market-cap weights (cached for 7 days)...")
    caps = {}

    def fetch_cap(ticker: str):
        try:
            cap = yf.Ticker(ticker).fast_info.get("marketCap")
            return ticker, float(cap) if cap and cap > 0 else np.nan
        except Exception:
            return ticker, np.nan

    with ThreadPoolExecutor(max_workers=16) as pool:
        futures = [pool.submit(fetch_cap, t) for t in tickers]
        for fut in as_completed(futures):
            t, cap = fut.result()
            if not np.isnan(cap):
                caps[t] = cap

    # A partial download must not replace a good cache.
    if len(caps) <= 450 and len(old_caps) > 450:
        print(f"Only {len(caps)} caps returned; keeping the previous weights.")
        return normalize_weights(old_caps)

    with open(WEIGHTS_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump({"fetched": datetime.now().strftime("%Y-%m-%d"), "caps": caps}, f)

    print(f"Fetched market caps for {len(caps)}/{len(tickers)} tickers.")
    return normalize_weights(caps)


# Backup member list, copied from Yahoo Finance's ^NDX components page
# (based on QQQ holdings as of 9/30/2026). Used only if the live list fails.
NASDAQ100_BACKUP = """
AAPL MSFT NVDA AVGO MU AMD CSCO ASML PLTR PANW INTC TXN CRWD AMAT SHOP LRCX ARM KLAC QCOM ADI
FTNT MRVL STX WDC ADP SNDK ADBE SNPS CDNS INTU DDOG MPWR NXPI LITE ROP PAYX WDAY MCHP ALAB TER CRWV MSTR
GOOGL GOOG META NFLX TMUS APP CMCSA TTWO AMZN TSLA PDD SBUX BKNG ABNB MAR MELI DASH ORLY ROST SPCX CSX
CTAS HON FAST PCAR HONA FER TRI WMT COST PEP MNST MDLZ CCEP KDP AMGN GILD ISRG VRTX REGN IDXX GEHC CEG
AEP XEL EXC LIN FANG BKR PYPL
""".split()


def get_nasdaq100_tickers() -> list[str]:
    """Current Nasdaq-100 members from stockanalysis.com, else the saved backup."""
    try:
        resp = requests.get("https://stockanalysis.com/list/nasdaq-100-stocks/",
                            headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        resp.raise_for_status()
        for table in pd.read_html(StringIO(resp.text)):
            if "Symbol" in table.columns and 90 <= len(table) <= 115:
                tickers = table["Symbol"].astype(str).str.strip()
                print(f"Nasdaq-100 list from stockanalysis.com: {len(table)} tickers")
                return sorted({t.replace(".", "-") for t in tickers})
        raise ValueError("table not found")
    except Exception as exc:
        print(f"::warning::Live Nasdaq-100 list unavailable ({exc}); using the saved Yahoo list.")
        return sorted(NASDAQ100_BACKUP)


def compute_rsi(close_df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Vectorized Wilder-style RSI across all tickers."""
    delta = close_df.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_cti_series(price: pd.Series, net_sentiment: pd.Series) -> pd.Series:
    """
    Composite Trend Indicator (-5 to +5) built from 5 independent pillars:
      1. Price vs 50-DMA (+1 / -1)
      2. Price vs 200-DMA (+1 / -1)
      3. 50-DMA Slope over 10 trading days (+1 / -1)
      4. 14-day RSI Momentum (>55 = +1, <45 = -1, else 0)
      5. Breadth Regime (Net Sentiment > +5 = +1, < -5 = -1, else 0)
    """
    sma50 = price.rolling(50).mean()
    sma200 = price.rolling(200).mean()
    rsi = compute_rsi(price.to_frame("p"))["p"]

    p1 = np.where(price > sma50, 1, -1)
    p2 = np.where(price > sma200, 1, -1)
    p3 = np.where(sma50 > sma50.shift(10), 1, -1)
    p4 = np.where(rsi > 55, 1, np.where(rsi < 45, -1, 0))
    p5 = np.where(net_sentiment > 5, 1, np.where(net_sentiment < -5, -1, 0))

    cti = pd.Series(p1 + p2 + p3 + p4 + p5, index=price.index).astype(int)
    return cti


def posture_from_cti(cti_val: int) -> str:
    if cti_val >= 2:
        return "BULLISH"
    if cti_val <= -2:
        return "BEARISH"
    return "NEUTRAL"


def last_change_date(series: pd.Series) -> str:
    """Find the most recent date where the state changed."""
    s = series.dropna()
    if s.empty:
        return "N/A"
    current = s.iloc[-1]
    changed = s[s != current]
    if changed.empty:
        return s.index[0].strftime("%m/%d/%Y")
    last_diff_idx = s.index.get_loc(changed.index[-1])
    since_dt = s.index[min(last_diff_idx + 1, len(s) - 1)]
    return since_dt.strftime("%m/%d/%Y")


def build_dataset(
    name: str,
    etf_price: pd.Series,
    longs_raw: pd.Series,
    avoids_raw: pd.Series,
) -> dict:
    """Smooth breadth, calculate Net Sentiment & CTI, and package for the dashboard."""
    df = pd.DataFrame({
        "price": etf_price,
        "longs": longs_raw.ewm(span=EMA_SPAN, adjust=False).mean(),
        "avoids": avoids_raw.ewm(span=EMA_SPAN, adjust=False).mean(),
    }).dropna()

    df["net"] = df["longs"] - df["avoids"]
    df["cti"] = compute_cti_series(df["price"], df["net"])
    df["posture"] = df["cti"].map(posture_from_cti)

    # Trim to output window (last ~1 trading year)
    out = df.tail(OUTPUT_DAYS)

    latest_cti = int(out["cti"].iloc[-1])
    latest_posture = out["posture"].iloc[-1]

    return {
        "ticker": name,
        "asOf": out.index[-1].strftime("%Y-%m-%d"),
        "posture": latest_posture,
        "postureSince": last_change_date(df["posture"]),
        "cti": latest_cti,
        "ctiSince": last_change_date(df["cti"]),
        "latest": {
            "price": round(float(out["price"].iloc[-1]), 2),
            "longs": round(float(out["longs"].iloc[-1]), 1),
            "avoids": round(float(out["avoids"].iloc[-1]), 1),
            "neutral": round(100.0 - float(out["longs"].iloc[-1]) - float(out["avoids"].iloc[-1]), 1),
            "netSentiment": round(float(out["net"].iloc[-1]), 1),
        },
        "dates": [d.strftime("%Y-%m-%d") for d in out.index],
        "prices": [round(float(x), 2) for x in out["price"]],
        "longs": [round(float(x), 2) for x in out["longs"]],
        "avoids": [round(float(x), 2) for x in out["avoids"]],
        "net": [round(float(x), 2) for x in out["net"]],
    }


def main():
    t0 = time.time()
    tickers = get_sp500_tickers()
    try:
        ndx = get_nasdaq100_tickers()
    except Exception as exc:
        print(f"WARNING: Nasdaq-100 list unavailable: {exc}")
        ndx = []
    universe = sorted(set(tickers) | set(ndx))
    all_symbols = universe + ["RSP", "VOO", "QQQ"]

    start_date = (datetime.today() - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%d")
    print(f"Downloading daily closes for {len(all_symbols)} tickers since {start_date}...")

    raw = yf.download(
        all_symbols,
        start=start_date,
        auto_adjust=True,
        progress=False,
        threads=True,
    )

    # Extract Close price matrix cleanly across yfinance versions
    closes = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw
    closes = closes.dropna(how="all")

    rsp_price = closes["RSP"].dropna()
    voo_price = closes["VOO"].dropna()
    stock_closes = closes[[c for c in universe if c in closes.columns]].ffill(limit=3)

    # 1. Classify every stock daily
    sma50 = stock_closes.rolling(50).mean()
    sma50_rising = sma50 > sma50.shift(5)
    sma50_falling = sma50 < sma50.shift(5)
    rsi14 = compute_rsi(stock_closes, 14)

    is_long = (stock_closes > sma50) & (sma50_rising | (rsi14 > 55))
    is_avoid = (stock_closes < sma50) & (sma50_falling | (rsi14 < 45))
    valid_mask = stock_closes.notna() & sma50.notna()

    sp500 = [c for c in tickers if c in stock_closes.columns]

    # 2. Equal-Weight (RSP) Breadth
    valid_counts = valid_mask[sp500].sum(axis=1).replace(0, np.nan)
    rsp_longs = (is_long & valid_mask)[sp500].sum(axis=1) / valid_counts * 100.0
    rsp_avoids = (is_avoid & valid_mask)[sp500].sum(axis=1) / valid_counts * 100.0

    # 3. Cap-weighted breadth for any list of members
    weights = get_market_cap_weights(list(stock_closes.columns))

    def cap_weighted(members):
        common = [c for c in members if c in stock_closes.columns and c in weights.index]
        w = weights.reindex(common)
        # Renormalize daily weights across only valid stocks that day
        total = valid_mask[common].astype(float).mul(w, axis=1).sum(axis=1).replace(0, np.nan)
        longs = (is_long[common] & valid_mask[common]).astype(float).mul(w, axis=1).sum(axis=1) / total * 100.0
        avoids = (is_avoid[common] & valid_mask[common]).astype(float).mul(w, axis=1).sum(axis=1) / total * 100.0
        return longs, avoids

    # 4. Build the payloads
    voo_longs, voo_avoids = cap_weighted(sp500)
    payload = {
        "generatedAt": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "RSP": build_dataset("RSP", rsp_price, rsp_longs, rsp_avoids),
        "VOO": build_dataset("VOO", voo_price, voo_longs, voo_avoids),
    }

    # QQQ must never stop RSP and VOO from updating.
    try:
        covered = [c for c in ndx if c in stock_closes.columns and c in weights.index
                   and valid_mask[c].iloc[-1]]
        if len(covered) < 90:
            raise ValueError(f"only {len(covered)} Nasdaq-100 stocks have data")
        qqq_longs, qqq_avoids = cap_weighted(ndx)
        payload["QQQ"] = build_dataset("QQQ", closes["QQQ"].dropna(), qqq_longs, qqq_avoids)
        print(f"Nasdaq-100 coverage: {len(covered)}/{len(ndx)}")
    except Exception as exc:
        print(f"::warning::QQQ not updated: {exc}")
        if os.path.exists(OUTPUT_JSON):
            with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
                previous = json.load(f)
            if "QQQ" in previous:
                payload["QQQ"] = previous["QQQ"]

    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved {OUTPUT_JSON} in {time.time() - t0:.1f}s")
    for key in [k for k in ("RSP", "VOO", "QQQ") if k in payload]:
        d = payload[key]
        lat = d["latest"]
        print(
            f"  [{key}] As of {d['asOf']} | Price: {lat['price']} | "
            f"Posture: {d['posture']} (since {d['postureSince']}) | "
            f"CTI: {d['cti']:+d} (since {d['ctiSince']}) | "
            f"Longs: {lat['longs']}% | Avoids: {lat['avoids']}% | Net: {lat['netSentiment']:+.1f}"
        )


if __name__ == "__main__":
    main()
