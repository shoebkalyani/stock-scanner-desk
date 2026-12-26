"""Refresh NSE main-board equity symbols using NSE's official security master.

EQ = normal rolling-settlement equity; BE = trade-to-trade equity. SME, ETFs,
REIT/InvIT units, debt and other series are excluded from the scanner universe.
The complete official master remains in EQUITY_L.csv for the IPO Base screen.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

MASTER_PATH = Path("EQUITY_L.csv")
UNIVERSE_PATH = Path("nse_equity_universe.csv")
URLS = (
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
    "Accept": "text/csv,text/plain,*/*",
    "Referer": "https://www.nseindia.com/",
}


def validate(frame: pd.DataFrame):
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    required = {"SYMBOL", "SERIES", "DATE OF LISTING", "NAME OF COMPANY"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing NSE columns: {sorted(missing)}")
    frame = frame.copy()
    frame["SYMBOL"] = frame["SYMBOL"].astype(str).str.strip().str.upper()
    frame["SERIES"] = frame["SERIES"].astype(str).str.strip().str.upper()
    eligible = frame[
        frame["SYMBOL"].ne("") & frame["SYMBOL"].ne("NAN")
        & frame["SERIES"].isin(["EQ", "BE"])
    ].drop_duplicates(subset=["SYMBOL", "SERIES"])
    eq_count = int(eligible["SERIES"].eq("EQ").sum())
    if len(eligible) < 1000 or eq_count < 900:
        raise ValueError(
            f"Refusing suspicious NSE response: {len(eligible)} EQ/BE rows, {eq_count} EQ"
        )
    universe = eligible[["SYMBOL", "SERIES"]].rename(columns={"SYMBOL": "Symbol", "SERIES": "Series"}).sort_values("Symbol")
    return frame, universe


def main():
    session = requests.Session()
    session.headers.update(HEADERS)
    try:
        session.get("https://www.nseindia.com/", timeout=15)
    except requests.RequestException:
        pass

    master = universe = None
    errors = []
    for url in URLS:
        try:
            response = session.get(url, timeout=30)
            response.raise_for_status()
            if not response.content or response.content.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                raise ValueError("NSE returned HTML instead of CSV")
            master, universe = validate(pd.read_csv(io.BytesIO(response.content)))
            break
        except Exception as exc:
            errors.append(f"{url}: {exc}")

    source = "official NSE download"
    if master is None:
        if not MASTER_PATH.exists():
            raise SystemExit("NSE download failed and no valid cached EQUITY_L.csv exists.")
        print("WARNING: NSE download failed; retaining the last valid committed master.")
        for error in errors:
            print(" -", error)
        master, universe = validate(pd.read_csv(MASTER_PATH))
        source = "last-known-good cached master"

    # Keep full NSE master for IPO listing-date logic; use EQ/BE-only CSV for scans.
    master.to_csv(MASTER_PATH, index=False)
    universe.to_csv(UNIVERSE_PATH, index=False)
    eq = int(universe["Series"].eq("EQ").sum())
    be = int(universe["Series"].eq("BE").sum())
    print(f"Universe source: {source}; {len(universe)} symbols ({eq} EQ, {be} BE).")


if __name__ == "__main__":
    main()
