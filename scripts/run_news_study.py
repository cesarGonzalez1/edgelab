#!/usr/bin/env python3
"""run_news_study.py - straddle sobre noticias (CPI/NFP) con UNA configuracion fijada de antemano.

PRE-REGISTRO (fijado antes de ver resultados de CPI/NFP, no se ajusta despues):
  - Config: distancia $1,200, take-profit $2,000, stop $450 (en dolares para 3 contratos),
    la misma "a priori" del estudio FOMC. NO hay grilla ni busqueda de parametros.
  - Instrumentos: NQ ($20/pto) y ES ($50/pto). 3 contratos, $5 comision round-turn por contrato.
  - Latencia de ordenes a mercado: 0/250/500/1000 ms (estres, ver straddle.simulate_straddle).
  - Slippage extra (entrada y salidas a mercado): 0, 150, 300, 600 USD en total.
  - Lectura: por tipo de evento (CPI, NFP) y simbolo. Si el IC95 del P&L medio por evento
    incluye 0 => "sin edge detectable". Se reporta tambien Apex Monte Carlo, que es optimista
    (muestra chica, sin MFE/MAE).
  - Cambiar cualquier parametro tras ver resultados = nuevo experimento con control de pruebas multiples.

Uso (desde la raiz de edgelab, con el venv):
    python scripts/run_news_study.py                       # CPI y NFP
    python scripts/run_news_study.py --names CPI           # solo uno
Lee data/raw/databento/{SIM}_tbbo_{YYYYMMDDTHHMM}_{NOMBRE}/*.dbn.zst (NO se sube a git).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from edgelab.news.study import Instrument, bootstrap_ci, prepare_ticks, run_grid

INSTRUMENTS = {"NQ": Instrument("NQ", 20.0), "ES": Instrument("ES", 50.0)}
DISTANCE, TAKE_PROFIT, STOP_LOSS = 1200.0, 2000.0, 450.0
CONTRACTS, COMMISSION = 3, 5.0
SLIPPAGES = (0.0, 150.0, 300.0, 600.0)
LATENCIES_MS = (0.0, 250.0, 500.0, 1000.0)   # estres de ejecucion, fijado antes de ver resultados
DIR_RE = re.compile(r"^(NQ|ES)_tbbo_(\d{8}T\d{4})_([A-Z]+)$")


def load_frame(folder: Path) -> pd.DataFrame | None:
    import databento as db
    files = sorted(folder.rglob("*.dbn.zst"))
    if not files:
        return None
    parts = [db.DBNStore.from_file(str(f)).to_df() for f in files]
    df = pd.concat(parts)
    df = df.reset_index().rename(columns={df.index.name or "index": "ts"})
    if "ts" not in df.columns:
        df = df.rename(columns={df.columns[0]: "ts"})
    df["ts"] = pd.to_datetime(df["ts"], utc=True)
    return df[["ts", "price", "bid_px_00", "ask_px_00"]]


def collect(root: Path, names: set[str], loader=load_frame):
    events, skipped = {}, []
    for d in sorted(root.iterdir()):
        m = DIR_RE.match(d.name)
        if not m or m.group(3) not in names:
            continue
        sym, tag, name = m.groups()
        df = loader(d)
        if df is None or df.empty:
            skipped.append(d.name)
            continue
        t = pd.Timestamp(tag, tz="UTC")
        events[(sym, t)] = (name, prepare_ticks(df))
    return events, skipped


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (name, sym, lat, slip), g in res.groupby(["name", "sym", "latency_ms", "slippage"]):
        x = g["pnl"].to_numpy()
        lo, hi = bootstrap_ci(x) if len(x) > 1 else (float("nan"), float("nan"))
        rows.append(dict(evento=name, sim=sym, lat_ms=lat, slippage=slip, n=len(x), llenados=int(g["filled"].sum()),
                         pnl_total=x.sum(), pnl_medio=x.mean(), ic95_lo=lo, ic95_hi=hi,
                         tp=int((g["exit_reason"] == "tp").sum()), stop=int((g["exit_reason"] == "stop").sum()),
                         tiempo=int((g["exit_reason"] == "time").sum()), prematuros=int(g["premature"].sum())))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw/databento")
    ap.add_argument("--names", nargs="+", default=["CPI", "NFP"])
    ap.add_argument("--out", default="data/processed/news_study_cpi_nfp.csv")
    a = ap.parse_args()
    ev, skipped = collect(Path(a.root), set(a.names))
    if not ev:
        raise SystemExit("No encontre carpetas de eventos; revisa --root")
    arrs = {k: v[1] for k, v in ev.items()}
    labels = {k: v[0] for k, v in ev.items()}
    parts = []
    for lat in LATENCIES_MS:
        part = run_grid(arrs, INSTRUMENTS, [DISTANCE], [TAKE_PROFIT], [STOP_LOSS], CONTRACTS, COMMISSION,
                        SLIPPAGES, latency_ms=lat)
        part["latency_ms"] = lat
        parts.append(part)
    res = pd.concat(parts, ignore_index=True)
    res["name"] = [labels[(s, t)] for s, t in zip(res["sym"], res["event_t"])]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out, index=False)
    s = summarize(res)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"{len(ev)} eventos-simbolo cargados; omitidos sin datos: {len(skipped)} {skipped[:5]}")
    print(s.round(1).to_string(index=False))
    print("\nIC95 que incluye 0 => sin edge detectable (regla pre-registrada). Resultados por evento en", a.out)


if __name__ == "__main__":
    main()
