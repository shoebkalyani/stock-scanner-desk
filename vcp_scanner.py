"""VCP swing scanner for NSE stocks. Run after market close.

Setup:  pip install yfinance pandas numpy
Stocks: download the Nifty 500 constituent CSV from niftyindices.com and keep it
        beside this file as ind_nifty500list.csv (needs a 'Symbol' column).
Run:    python vcp_scanner.py
"""
import numpy as np
import pandas as pd

CAPITAL = 1_000_000          # your trading capital in rupees
RISK_PCT = 0.01              # capital risked per trade (1%)
MAX_POSITION = 0.20          # max capital in one stock (20%)
MIN_TURNOVER = 10e7          # Rs 10 crore average daily traded value
UNIVERSE = "nse_equity_universe.csv"


def trend_ok(d):
    """Stage 2 uptrend (Minervini trend template)."""
    c = d.Close
    s50, s150, s200 = (c.rolling(n).mean() for n in (50, 150, 200))
    x = c.iloc[-1]
    return bool(
        x > s50.iloc[-1] > s150.iloc[-1] > s200.iloc[-1]
        and s200.iloc[-1] > s200.iloc[-21]
        and x >= 1.30 * d.Low.tail(252).min()
        and x >= 0.75 * d.High.tail(252).max()
    )


def contractions(d):
    """Pullbacks (peak, trough, depth) since the highest high of the last 130 bars."""
    base = d.tail(130)
    h, l = base.High.values, base.Low.values
    atr_pct = ((d.High - d.Low) / d.Close).tail(50).mean()
    swing = min(max(0.03, 1.5 * atr_pct), 0.06)   # minimum move that counts as a swing
    start = int(np.argmax(h))
    peak, trough, falling, out = h[start], h[start], True, []
    for i in range(start + 1, len(base)):
        if falling:
            trough = min(trough, l[i])
            if h[i] >= trough * (1 + swing):
                if (peak - trough) / peak >= swing:
                    out.append((peak, trough, (peak - trough) / peak))
                peak, falling = h[i], False
        else:
            peak = max(peak, h[i])
            if l[i] <= peak * (1 - swing):
                trough, falling = l[i], True
    if falling and (peak - trough) / peak >= swing:
        out.append((peak, trough, (peak - trough) / peak))
    return out


def analyse(d):
    """Return a setup dict, or None. The pattern is read up to the previous bar,
    so that today's candle can be tested as a breakout."""
    d = d.dropna()
    if len(d) < 260:
        return None
    hist, today = d.iloc[:-1], d.iloc[-1]
    vol50 = hist.Volume.tail(50).mean()
    if vol50 * today.Close < MIN_TURNOVER or not trend_ok(hist):
        return None

    cons = contractions(hist)
    if not 2 <= len(cons) <= 6:
        return None
    depths = [c[2] for c in cons]
    if not (0.08 <= depths[0] <= 0.35 and depths[-1] <= 0.10):
        return None
    if any(b > 0.80 * a for a, b in zip(depths, depths[1:])):   # each one clearly smaller
        return None

    pivot, low = cons[-1][0], cons[-1][1]
    dry = hist.Volume.tail(10).mean() / vol50
    if dry > 0.85 or hist.Close.iloc[-1] > pivot:
        return None

    vol_x = today.Volume / vol50
    if pivot < today.Close <= pivot * 1.03 and vol_x >= 1.5:
        status, entry = "BREAKOUT", today.Close
    elif pivot * 0.94 <= today.Close <= pivot:
        status, entry = "WATCH", pivot * 1.002
    else:
        return None

    stop = low * 0.995
    risk = entry - stop
    if risk <= 0 or risk / entry > 0.08:      # skip wide stops
        return None
    qty = int(min(CAPITAL * RISK_PCT / risk, CAPITAL * MAX_POSITION / entry))
    return {
        "Status": status, "Close": round(today.Close, 1),
        "Contractions": " > ".join(f"{x:.0%}" for x in depths),
        "Pivot": round(pivot, 1), "Entry": round(entry, 1), "Stop": round(stop, 1),
        "Risk%": round(100 * risk / entry, 1), "Target_2R": round(entry + 2 * risk, 1),
        "Qty": qty, "DryUp": round(dry, 2), "VolX": round(vol_x, 2),
    }


def rs_score(c):
    """Weighted 3/6/12-month return, recent quarter counted double."""
    return sum(w * (c.iloc[-1] / c.iloc[-n] - 1) for n, w in ((63, .5), (126, .25), (252, .25)))


def main():
    import yfinance as yf
    symbols = [s.strip() + ".NS" for s in pd.read_csv(UNIVERSE).Symbol]
    data = {}
    for i in range(0, len(symbols), 50):
        batch = symbols[i:i + 50]
        raw = yf.download(batch, period="2y", auto_adjust=True,
                          group_by="ticker", progress=False)
        for s in batch:
            if s in raw.columns.get_level_values(0):
                d = raw[s].dropna()
                if len(d) >= 260:
                    data[s] = d
    if not data:
        raise SystemExit("No price data downloaded. Check connection and symbol list.")

    nifty = yf.download("^NSEI", period="1y", progress=False)["Close"].squeeze().dropna()
    healthy = nifty.iloc[-1] > nifty.rolling(50).mean().iloc[-1]
    print(f"Data up to {nifty.index[-1].date()} | Stocks loaded: {len(data)}")
    print("Market: Nifty above 50 DMA" if healthy
          else "CAUTION: Nifty below 50 DMA. Halve size or stay out.")

    rank = pd.Series({s: rs_score(d.Close) for s, d in data.items()}).rank(pct=True) * 100
    rows = []
    for s, d in data.items():
        if rank[s] >= 70:
            r = analyse(d)
            if r:
                rows.append({"Symbol": s[:-3], "RS": int(rank[s]), **r})
    if not rows:
        print("No VCP setups today.")
        return
    out = pd.DataFrame(rows).sort_values(["Status", "RS"], ascending=[True, False])
    print(out.to_string(index=False))
    out.to_csv("vcp_results.csv", index=False)


if __name__ == "__main__":
    main()
