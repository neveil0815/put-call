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
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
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
MIN_DRAWDOWN = 0.10           # Startwert des Schiebereglers im Chart (0.10 = Pfeile nur ab 10 % unter dem 52-Wochen-Hoch)
DRAWDOWN_LEVELS = [0.0, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]   # Stufen des Schiebereglers
MAX_SECONDS = 50 * 60         # Zeitbudget pro Lauf fürs Sammeln der Daten
WORKERS = 4                   # parallele Abrufe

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


def fetch_day(day):
    """Gibt (Ergebnis, html) zurück. Ergebnis: (call, put) | None (keine Daten) | "error"."""
    for attempt in range(3):
        try:
            r = requests.get(DAILY_URL.format(d=day.isoformat()), headers=HEADERS, timeout=20)
            if r.status_code == 200:
                return parse_daily_page(r.text), r.text
        except requests.RequestException:
            pass
        time.sleep(1 + attempt)
    return "error", ""


def scrape_recent(first_day: date) -> pd.DataFrame:
    """Holt die Cboe-Tagesstatistik (parallel, mit Zeitbudget). Ergebnis liegt in CACHE."""
    if CACHE.exists():
        cached = pd.read_csv(CACHE, parse_dates=["date"])
    else:
        cached = pd.DataFrame({"date": pd.to_datetime([]), "call": [], "put": []})
    rows = cached.to_dict("records")
    have = set(cached["date"].dt.date)
    ok = int((cached["call"] > 0).sum())

    today = date.today()
    last = today if datetime.now(timezone.utc).hour >= 22 else today - timedelta(days=1)
    days = (first_day + timedelta(n) for n in range((last - first_day).days + 1))
    todo = [d for d in days if d.weekday() < 5 and d not in have]
    print(f"{len(todo)} Tage zu holen (Zeitbudget {MAX_SECONDS // 60} Min.) ...", flush=True)

    t0 = time.time()
    with ThreadPoolExecutor(WORKERS) as ex:
        for i in range(0, len(todo), 40):
            if time.time() - t0 > MAX_SECONDS:
                print("Zeitbudget erreicht - Rest folgt beim nächsten Lauf.")
                break
            batch = todo[i:i + 40]
            results = list(ex.map(fetch_day, batch))
            for day, (res, html) in zip(batch, results):
                if res == "error":
                    continue                      # Netzwerkproblem: später erneut versuchen
                if res is None:
                    if ok > 0:                    # Feiertag/keine Daten: merken, nicht erneut abfragen
                        rows.append({"date": pd.Timestamp(day), "call": 0, "put": 0})
                    continue
                rows.append({"date": pd.Timestamp(day), "call": res[0], "put": res[1]})
                ok += 1
            if ok == 0:
                txt = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", results[0][1]))
                raise RuntimeError(
                    "Keine Daten aus den Cboe-Seiten lesbar. Vermutlich lädt Cboe die Tabelle per "
                    f"JavaScript nach. Länge HTML: {len(results[0][1])}, "
                    f"'SUM OF ALL PRODUCTS' enthalten: {'SUM OF ALL PRODUCTS' in results[0][1]}. "
                    f"Textanfang: {txt[:300]!r}")
            pd.DataFrame(rows).to_csv(CACHE, index=False)
            print(f"  {min(i + 40, len(todo))}/{len(todo)} (bis {batch[-1]})", flush=True)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date")
    df.to_csv(CACHE, index=False)
    df = df[df["call"] > 0]
    # Feiertage liefern manchmal die Zahlen des Vortags -> identische Volumina entfernen
    return df[~((df["call"] == df["call"].shift()) & (df["put"] == df["put"].shift()))]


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
    # Trace 0: S&P 500
    fig.add_trace(go.Scatter(x=df.index, y=spx, name="S&P 500", line=dict(color="#dddddd")), 1, 1)

    # Traces 1..n: Boden-Pfeile, je einer pro Drawdown-Stufe. Der Schieberegler oben blendet um.
    dd = spx / spx.rolling(252, min_periods=1).max() - 1      # Abstand zum 52-Wochen-Hoch
    levels = sorted(set(DRAWDOWN_LEVELS) | {MIN_DRAWDOWN})
    marker_idx = list(range(1, 1 + len(levels)))
    for lv in levels:
        idx = df.index[df["buy"] & (dd <= -lv)]
        name = "Boden-Signal" if lv == 0 else f"Boden-Signal (S&P mind. {lv * 100:g} % unter 52-Wochen-Hoch)"
        fig.add_trace(go.Scatter(x=idx, y=spx.reindex(idx), mode="markers", name=name,
                                 visible=(lv == MIN_DRAWDOWN),
                                 marker=dict(color="#00cc66", size=11, symbol="triangle-up")), 1, 1)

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

    # Alle Traces auf dieselbe x-Achse legen: dann geht die senkrechte Hilfslinie durch alle
    # drei Charts, und das Hover-Fenster zeigt die Werte aller Charts für denselben Tag.
    fig.update_traces(xaxis="x")
    # Unsichtbare Ankerpunkte auf den beiden unteren (sonst leeren) Zeitachsen. Ohne sie nimmt
    # "Autoscale" für diese Achsen einen Standardbereich um 1970 an und der Chart hat links Leerraum.
    anchor_x = [df.index[0], df.index[-1]]
    for ax, y0 in (("2", df["ind"].dropna().iloc[0]), ("3", df["ratio"].dropna().iloc[0])):
        fig.add_trace(go.Scatter(x=anchor_x, y=[y0, y0], xaxis="x" + ax, yaxis="y" + ax,
                                 mode="markers", marker=dict(opacity=0), hoverinfo="skip",
                                 showlegend=False))

    fig.update_yaxes(type="log", row=1, col=1)
    last = df.index[-1]
    fig.update_xaxes(range=[last - pd.Timedelta(days=730), last + pd.Timedelta(days=10)],
                     hoverformat="%a, %d.%m.%Y", showspikes=True, spikemode="across",
                     spikesnap="cursor", spikethickness=1, spikecolor="#888888", spikedash="solid")

    # Schieberegler: Mindest-Abstand des S&P zum 52-Wochen-Hoch, ab dem Pfeile gezeigt werden
    steps = [dict(method="restyle", label="alle" if lv == 0 else f"{lv * 100:g} %",
                  args=[{"visible": [j == k for j in range(len(levels))]}, marker_idx])
             for k, lv in enumerate(levels)]
    slider = dict(active=levels.index(MIN_DRAWDOWN), steps=steps, x=0.02, len=0.96,
                  y=1.09, yanchor="bottom", pad=dict(t=0, b=0),
                  currentvalue=dict(prefix="Pfeile nur, wenn S&P mindestens so weit unter dem "
                                           "52-Wochen-Hoch liegt: ", xanchor="left"))
    # Transparenter Plot-Hintergrund: Die Ankerpunkte oben erzeugen zusätzliche Teil-Charts, deren
    # (sonst deckender) Hintergrund die Linien der beiden unteren Charts verdecken würde.
    fig.update_layout(template="plotly_dark", height=980, hovermode="x unified",
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="#111111",
                      margin=dict(t=130), sliders=[slider],
                      legend=dict(orientation="h", y=-0.06))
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
