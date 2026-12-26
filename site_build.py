"""Runs the VCP scan and writes site/data.json for the website."""
import json, shutil, os, time
import pandas as pd
import yfinance as yf
import vcp_scanner as v

symbols = [s.strip() + ".NS" for s in pd.read_csv(v.UNIVERSE).Symbol]
data = {}
for i in range(0, len(symbols), 50):
    batch = symbols[i:i + 50]
    raw = yf.download(batch, period="10y", auto_adjust=False, group_by="ticker", progress=False)
    for s in batch:
        if s in raw.columns.get_level_values(0):
            d = raw[s].dropna()
            if len(d) >= 260:
                data[s] = d
if len(data) < 0.7 * len(symbols):
    raise SystemExit(f"Only {len(data)} stocks downloaded; keeping the old site.")

nifty = yf.download("^NSEI", period="1y", progress=False)["Close"].squeeze().dropna()
rank = pd.Series({s: v.rs_score(d.Close) for s, d in data.items()}).rank(pct=True) * 100
above = sum(d.Close.iloc[-1] > d.Close.tail(50).mean() for d in data.values())


def ohlc(d):
    return d[["Open", "High", "Low", "Close"]].tail(90).astype(float).round(1).values.tolist()


def item(s, extra):
    c = data[s].Close
    return {"Symbol": s[:-3], "RS": int(rank[s]), "Close": round(float(c.iloc[-1]), 1),
            "chart": [round(float(x), 1) for x in c.tail(130)], "k": ohlc(data[s]), **extra}


def liquid(d):
    return d.Volume.tail(50).mean() * d.Close.iloc[-1] >= v.MIN_TURNOVER


near, multi = [], []
for s, d in data.items():
    if not liquid(d):
        continue
    c = float(d.Close.iloc[-1])
    vol50 = d.Volume.iloc[-55:-5].mean()

    # Within 5% of the 52-week high and above the 50-day average
    high52 = float(d.High.tail(252).max())
    if c >= 0.95 * high52 and c > d.Close.tail(50).mean():
        new = d.High.iloc[-1] >= high52
        near.append(item(s, {"Status": "NEW HIGH" if new else "NEAR",
                             "High52": round(high52, 1),
                             "FromHigh%": round(100 * (c / high52 - 1), 1),
                             "VolX": round(float(d.Volume.iloc[-1] / d.Volume.iloc[-51:-1].mean()), 1)}))

    # Old high (at least 1 year old) being tested or broken in the last 5 sessions
    for years in (10, 5, 3):
        if len(d) < years * 245:
            continue
        old = d.High.iloc[-years * 252:-5]
        level = float(old.max())
        age = len(old) - int(old.values.argmax()) + 5
        if age >= 252 and 0.95 * level <= c <= 1.10 * level:
            multi.append(item(s, {"Status": "BREAKOUT" if c > level else "NEAR",
                                  "Lookback": f"{years} yr", "BaseYears": round(age / 252, 1),
                                  "Pivot": round(level, 1),
                                  "Above%": round(100 * (c / level - 1), 1),
                                  "VolX": round(float(d.Volume.tail(5).max() / vol50), 1)}))
            break

# IPO base: listed in the last 2 years, at least 4 weeks of sideways action under its high
master = pd.read_csv("EQUITY_L.csv")
master.columns = master.columns.str.strip()
listed = pd.to_datetime(master["DATE OF LISTING"].str.strip(), format="%d-%b-%Y", errors="coerce")
recent = (master.SERIES.str.strip() == "EQ") & (listed >= pd.Timestamp.today() - pd.DateOffset(years=2))
ipos = [s.strip() + ".NS" for s in master.SYMBOL[recent]]
ipo = []
for i in range(0, len(ipos), 50):
    batch = ipos[i:i + 50]
    raw = yf.download(batch, period="3y", auto_adjust=False, group_by="ticker", progress=False)
    for s in batch:
        if s not in raw.columns.get_level_values(0):
            continue
        d = raw[s].dropna()
        if len(d) < 30 or not liquid(d):
            continue
        old = d.High.iloc[5:-5]                      # ignore listing-week spikes
        level = float(old.max())
        pos = int(old.values.argmax())
        age = len(old) - pos + 5
        depth = 1 - float(d.Low.iloc[pos + 5:].min()) / level
        c = float(d.Close.iloc[-1])
        if age >= 20 and depth <= 0.40 and 0.90 * level <= c <= 1.05 * level:
            ipo.append({"Symbol": s[:-3], "Close": round(c, 1),
                        "chart": [round(float(x), 1) for x in d.Close.tail(130)], "k": ohlc(d),
                        "Status": "BREAKOUT" if c > level else "NEAR",
                        "Pivot": round(level, 1), "Above%": round(100 * (c / level - 1), 1),
                        "BaseWeeks": round(age / 5), "Depth%": round(100 * depth)})

vcp = []
for s, d in data.items():
    if rank[s] >= 70:
        r = v.analyse(d)
        if r:
            r.pop("Qty")
            vcp.append(item(s, {k: (x if isinstance(x, str) else float(x)) for k, x in r.items()}))
leaders = [item(s, {"FromHigh%": round(float(100 * (data[s].Close.iloc[-1] / data[s].High.tail(252).max() - 1)), 1)})
           for s in rank.sort_values(ascending=False).head(50).index]


# Fundamentals, fetched only for stocks that passed a price scan
def pct(x):
    return None if x is None else round(100 * x, 1)


cache = {}


def fundamentals(sym):
    if sym not in cache:
        try:
            i = yf.Ticker(sym + ".NS").info
        except Exception:
            i = {}
        roe, sales, profit = pct(i.get("returnOnEquity")), pct(i.get("revenueGrowth")), pct(i.get("earningsGrowth"))
        debt = i.get("debtToEquity")                # Yahoo gives this as a percentage
        margin = pct(i.get("profitMargins"))
        if None in (roe, margin):
            grade = "No data"
        else:
            finance = i.get("sector") == "Financial Services"
            ok_debt = finance or debt is None or debt <= 150
            growing = sales is None or sales >= 0
            grade = "Strong" if roe >= 12 and margin >= 5 and growing and ok_debt else "Weak"
        cache[sym] = {"Fund": grade, "ROE%": roe, "Margin%": margin, "Sales%": sales, "Profit%": profit}
        time.sleep(0.5)
    return cache[sym]


for r in vcp + near + multi + ipo:
    r.update(fundamentals(r["Symbol"]))

os.makedirs("site", exist_ok=True)
shutil.copy("index.html", "site/index.html")
with open("site/data.json", "w") as f:
    json.dump({"date": str(nifty.index[-1].date()),
               "niftyOk": bool(nifty.iloc[-1] > nifty.tail(50).mean()),
               "breadth": round(100 * int(above) / len(data)),
               "scanned": len(data),
               "ipo": sorted(ipo, key=lambda x: (x["Status"], x["Symbol"])),
               "near": sorted(near, key=lambda x: -x["RS"]),
               "multi": sorted(multi, key=lambda x: (x["Status"], -x["RS"])),
               "vcp": sorted(vcp, key=lambda x: (x["Status"], -x["RS"])),
               "rs": leaders}, f, allow_nan=False)
print("VCP:", len(vcp), "| Near 52w high:", len(near), "| Multi-year:", len(multi), "| IPO base:", len(ipo))
