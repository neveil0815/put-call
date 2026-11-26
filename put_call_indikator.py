"""
Put/Call-Oszillator im Stil des CrystalBull "CB Put/Call Indicator".

Wichtig: Die Original-Formel von CrystalBull ist nicht öffentlich. Das hier ist ein
Nachbau der Idee (Kontra-Indikator auf Basis des CBOE Total Put/Call Ratio):

  Spread  = 10-Tage-Schnitt - 60-Tage-Schnitt des Put/Call-Ratios
  Z-Score = Spread / rollende Standardabweichung des Spreads (ca. 2 Jahre)
  Indikator = -Z-Score * 25   ->  +-2 Sigma entspricht +-50

  Indikator <= -50 : "überverkauft" (Put-Panik, Angst)  -> Bodenbildung möglich
  Indikator >= +50 : "überkauft"   (Calls dominieren)   -> Gefahr einer Korrektur

Aufruf:   python put_call_indikator.py
Benötigt: pip install pandas numpy requests plotly yfinance
"""
import re
import time
from datetime import date, timedelta
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

# ----------------------------------------------------------------- Einstellungen
START = "2019-10-07"          # Cboe-CSV endet am 04.10.2019, ab hier wird gescrapt
FAST, SLOW = 10, 60           # gleitende Durchschnitte des Put/Call-Ratios
NORM_WINDOW = 500             # Handelstage für die Normierung (ca. 2 Jahre)
SCALE = 25                    # +-2 Sigma = +-50
THRESHOLD = 50                # Überkauft/Überverkauft-Linien
CACHE = Path("pc_cache.csv")  # bereits geholte Tage (spart Zeit beim nächsten Lauf)
MANUAL = Path("pc_manual.csv")  # Optional: eigene Werte, Spalten: date,ratio
OUT = "put_call_chart.html"

CSV_URL = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/totalpc.csv"
DAILY_URL = "https://www.cboe.com/us/options/market_statistics/daily/?dt={d}"
HEADERS = {"User-Agent": "Mozilla/5.0 (put-call-research script)"}


# ----------------------------------------------------------------- Daten holen
def load_cboe_csv() -> pd.Series:
    """Historische Cboe-Datei (11/2006 bis 10/2019)."""
    text = requests.get(CSV_URL, headers=HEADERS, timeout=30).text
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().upper().startswith("DATE"))
    df = pd.read_csv(StringIO("\n".join(lines[start:])))
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], format="mixed")
    ratio_col = [c for c in df.columns if "ratio" in c][0]
    return df.set_index("date")[ratio_col].astype(float).rename("ratio")


def parse_daily_page(html: str):
    """Liest (Call-Volumen, Put-Volumen) aus der Cboe-Tagesstatistik. None, wenn nicht gefunden."""
    text = re.sub(r"<[^>]+>", " ", html)
    text = re.sub(r"\s+", " ", text)
    m = re.search(r"SUM OF ALL PRODUCTS.*?VOLUME ([\d,]+) ([\d,]+) ([\d,]+)", text)
    if not m:
        return None
    call, put = int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))
    return (call, put) if call > 0 else None


def scrape_recent(first_day: date) -> pd.DataFrame:
    """Holt Tag für Tag die Cboe-Tagesstatistik. Ergebnis wird in CACHE gespeichert."""
    if CACHE.exists():
        cached = pd.read_csv(CACHE, parse_dates=["date"])
    else:
        cached = pd.DataFrame({"date": pd.to_datetime([]), "call": [], "put": []})
    have = set(cached["date"].dt.date)
    rows = cached.to_dict("records")
    day, today = first_day, date.today()
    todo = [d for d in (first_day + timedelta(n) for n in range((today - first_day).days + 1))
            if d.weekday() < 5 and d not in have]
    print(f"{len(todo)} Tage zu holen (einmalig kann das einige Minuten dauern) ...")
    for i, day in enumerate(todo, 1):
        try:
            r = requests.get(DAILY_URL.format(d=day.isoformat()), headers=HEADERS, timeout=30)
            vols = parse_daily_page(r.text)
        except requests.RequestException as e:
            print("  Netzwerkfehler", day, e)
            vols = None
        if vols:
            rows.append({"date": pd.Timestamp(day), "call": vols[0], "put": vols[1]})
        if i % 50 == 0:
            pd.DataFrame(rows).to_csv(CACHE, index=False)
            print(f"  {i}/{len(todo)} ({day})")
        time.sleep(0.4)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    # Feiertage liefern oft die Zahlen des Vortags -> identische Volumina entfernen
    df = df[~((df["call"] == df["call"].shift()) & (df["put"] == df["put"].shift()))]
    df.to_csv(CACHE, index=False)
    return df


def load_ratio() -> pd.Series:
    old = load_cboe_csv()
    old = old[old.index < pd.Timestamp(START)]
    new = scrape_recent(date.fromisoformat(START))
    parts = [old]
    if not new.empty:
        parts.append((new["put"] / new["call"]).set_axis(new["date"]).rename("ratio"))
    if MANUAL.exists():  # eigene Werte haben Vorrang
        m = pd.read_csv(MANUAL, parse_dates=["date"]).set_index("date")["ratio"].astype(float)
        parts.append(m)
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.rename("ratio")


def load_sp500(start: str) -> pd.Series:
    import yfinance as yf
    px = yf.download("^GSPC", start=start, auto_adjust=True, progress=False)["Close"]
    px = px.squeeze()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px.rename("spx")


# ----------------------------------------------------------------- Indikator
def build_indicator(ratio: pd.Series) -> pd.DataFrame:
    df = pd.DataFrame({"ratio": ratio})
    df["fast"] = df["ratio"].rolling(FAST).mean()
    df["slow"] = df["ratio"].rolling(SLOW).mean()
    spread = df["fast"] - df["slow"]
    sigma = spread.rolling(NORM_WINDOW, min_periods=NORM_WINDOW // 2).std()
    df["ind"] = (-(spread / sigma) * SCALE).clip(-100, 100)
    prev = df["ind"].shift()
    # Signal: Indikator dreht aus dem überverkauften Bereich nach oben (möglicher Boden)
    df["buy"] = (prev <= -THRESHOLD) & (df["ind"] > -THRESHOLD)
    # Gegenstück: Indikator verlässt den überkauften Bereich nach unten
    df["sell"] = (prev >= THRESHOLD) & (df["ind"] < THRESHOLD)
    return df


# ----------------------------------------------------------------- Chart
def make_chart(df: pd.DataFrame, spx: pd.Series, out: str = OUT):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    spx = spx.reindex(df.index.union(spx.index)).ffill().reindex(df.index)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.45, 0.35, 0.20],
                        subplot_titles=("S&P 500 (log)", "Put/Call-Oszillator (Nachbau)",
                                        "CBOE Total Put/Call Ratio"))
    fig.add_trace(go.Scatter(x=df.index, y=spx, name="S&P 500", line=dict(color="#dddddd")), 1, 1)
    for col, name, color, sym in (("buy", "Dreht aus überverkauft", "#00cc66", "triangle-up"),
                                  ("sell", "Dreht aus überkauft", "#ff4d4d", "triangle-down")):
        idx = df.index[df[col]]
        fig.add_trace(go.Scatter(x=idx, y=spx.reindex(idx), mode="markers", name=name,
                                 marker=dict(color=color, size=10, symbol=sym)), 1, 1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ind"], name="Oszillator",
                             line=dict(color="#2a9df4")), 2, 1)
    fig.add_hline(y=THRESHOLD, line_color="#cc2222", row=2, col=1)
    fig.add_hline(y=-THRESHOLD, line_color="#22aa22", row=2, col=1)
    fig.add_hline(y=0, line_color="#666666", line_dash="dot", row=2, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["ratio"], name="P/C täglich",
                             line=dict(color="#d9d900", width=1)), 3, 1)
    fig.add_trace(go.Scatter(x=df.index, y=df["fast"], name=f"{FAST} DMA",
                             line=dict(color="#2a9df4")), 3, 1)
    fig.add_trace(go.Scatter(x=df.index, y=df["slow"], name=f"{SLOW} DMA",
                             line=dict(color="#00cc66")), 3, 1)
    fig.update_yaxes(type="log", row=1, col=1)
    last = df.index[-1]
    fig.update_xaxes(range=[last - pd.Timedelta(days=730), last + pd.Timedelta(days=10)])
    fig.update_layout(template="plotly_dark", height=950, hovermode="x unified",
                      legend=dict(orientation="h", y=-0.05))
    fig.write_html(out, include_plotlyjs="cdn")
    print("Chart gespeichert:", out)


if __name__ == "__main__":
    ratio = load_ratio()
    ind = build_indicator(ratio)
    spx = load_sp500(ind.index[0].strftime("%Y-%m-%d"))
    last = ind.dropna(subset=["ind"]).iloc[-1]
    print(f"Letzter Wert ({ind.dropna(subset=['ind']).index[-1].date()}): "
          f"Oszillator {last['ind']:.1f} | P/C {last['ratio']:.2f} | "
          f"{FAST}DMA {last['fast']:.2f} | {SLOW}DMA {last['slow']:.2f}")
    make_chart(ind, spx)
    try:
        import webbrowser, os
        webbrowser.open("file://" + os.path.abspath(OUT))
    except Exception:
        pass
