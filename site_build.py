"""Runs the VCP scan and writes site/data.json for the website."""
import json, shutil, os
import pandas as pd
import yfinance as yf
import vcp_scanner as v

symbols = [s.strip() + ".NS" for s in pd.read_csv(v.UNIVERSE).Symbol]
data = {}
for i in range(0, len(symbols), 50):
    batch = symbols[i:i + 50]
    raw = yf.download(batch, period="2y", auto_adjust=True, group_by="ticker", progress=False)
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


def item(s, extra):
    c = data[s].Close
    return {"Symbol": s[:-3], "RS": int(rank[s]), "Close": round(float(c.iloc[-1]), 1),
            "chart": [round(float(x), 1) for x in c.tail(130)], **extra}


vcp = []
for s, d in data.items():
    if rank[s] >= 70:
        r = v.analyse(d)
        if r:
            r.pop("Qty")
            vcp.append(item(s, {k: (x if isinstance(x, str) else float(x)) for k, x in r.items()}))
leaders = [item(s, {"FromHigh%": round(float(100 * (data[s].Close.iloc[-1] / data[s].High.tail(252).max() - 1)), 1)})
           for s in rank.sort_values(ascending=False).head(50).index]

os.makedirs("site", exist_ok=True)
shutil.copy("index.html", "site/index.html")
with open("site/data.json", "w") as f:
    json.dump({"date": str(nifty.index[-1].date()),
               "niftyOk": bool(nifty.iloc[-1] > nifty.tail(50).mean()),
               "breadth": round(100 * int(above) / len(data)),
               "scanned": len(data),
               "vcp": sorted(vcp, key=lambda x: (x["Status"], -x["RS"])),
               "rs": leaders}, f, allow_nan=False)
print("VCP setups:", len(vcp))
