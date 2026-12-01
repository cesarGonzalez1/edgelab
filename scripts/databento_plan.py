#!/usr/bin/env python3
"""databento_plan.py - estima costo y descarga datos CME (GLBX.MDP3) para edgelab.

Uso (la clave va en una variable de entorno, nunca en el codigo):
    export DATABENTO_API_KEY=db-xxxxxxxx
    python databento_plan.py cost                    # SOLO estima, no gasta nada
    python databento_plan.py cost --events events.csv
    python databento_plan.py submit --yes            # envia jobs batch (cobra)
    python databento_plan.py fetch                   # baja los jobs terminados

events.csv (UTC):  event_utc,name
                   2026-10-14T12:30:00Z,CPI
"""
import argparse, json, os, sys
from pathlib import Path
import pandas as pd
import databento as db

DATASET = "GLBX.MDP3"
BAR_SYMBOLS = ["6A.v.0", "NQ.v.0", "ES.v.0"]   # frente por volumen, SIN ajuste de roll
NEWS_SYMBOLS = ["NQ.v.0", "ES.v.0"]
START, END = "2021-01-01", "2026-11-01"
PRE, POST = pd.Timedelta(minutes=30), pd.Timedelta(minutes=60)
NEWS_SCHEMA = "tbbo"   # tambien: trades (mas barato, sin quotes)
OUT = Path("data/raw/databento")
JOBS = OUT / "jobs.json"   # cada submit AGREGA ids a este archivo


def client():
    key = os.environ.get("DATABENTO_API_KEY")
    if not key:
        sys.exit("Falta la variable de entorno DATABENTO_API_KEY")
    return db.Historical(key)


def build_requests(events_csv=None, with_1s=False, bars=True):
    reqs = []
    for s in (BAR_SYMBOLS if bars else []):
        reqs.append(dict(name=f"{s.split('.')[0]}_ohlcv-1m", symbols=[s],
                         schema="ohlcv-1m", start=START, end=END))
    if with_1s and bars:
        reqs.append(dict(name="6A_ohlcv-1s", symbols=["6A.v.0"],
                         schema="ohlcv-1s", start=START, end=END))
    if events_csv:
        ev = pd.read_csv(events_csv)
        ev["t"] = pd.to_datetime(ev["event_utc"], utc=True)
        for _, r in ev.iterrows():
            tag = r["t"].strftime("%Y%m%dT%H%M")
            for s in NEWS_SYMBOLS:
                reqs.append(dict(name=f"{s.split('.')[0]}_{NEWS_SCHEMA}_{tag}_{r['name']}",
                                 symbols=[s], schema=NEWS_SCHEMA,
                                 start=(r["t"] - PRE).isoformat(),
                                 end=(r["t"] + POST).isoformat()))
    return reqs


def common(r):
    return dict(dataset=DATASET, symbols=r["symbols"], schema=r["schema"],
                start=r["start"], end=r["end"], stype_in="continuous")


def with_retry(fn, tries=5):
    """Reintenta errores del servidor (5xx, timeouts) con espera creciente. No reintenta errores 4xx."""
    import time
    from databento.common.error import BentoClientError
    for i in range(tries):
        try:
            return fn()
        except BentoClientError:
            raise
        except Exception as e:
            if i == tries - 1:
                raise
            espera = 2 ** i
            print(f"  fallo temporal ({type(e).__name__}); reintento en {espera}s")
            time.sleep(espera)


def cmd_cost(a):
    from concurrent.futures import ThreadPoolExecutor
    c = client()
    reqs = build_requests(a.events, a.with_1s, not a.no_bars)
    print(f"{len(reqs)} pedidos, {a.workers} consultas a la vez (no cobra)...")
    def one(r):
        try:
            return r["name"], with_retry(lambda: c.metadata.get_cost(**common(r)))
        except Exception as e:
            return r["name"], e
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(one, reqs))
    total, fallas = 0.0, 0
    for n, usd in rows:
        if isinstance(usd, Exception):
            fallas += 1; print(f"{n:<48} FALLO: {type(usd).__name__}")
        else:
            total += usd; print(f"{n:<48} ${usd:8.4f}")
    print(f"\nTOTAL estimado: ${total:.4f} de {len(rows)-fallas}/{len(rows)} pedidos  (credito gratis: $125)")
    if fallas:
        print(f"OJO: {fallas} consultas fallaron; el total esta incompleto. Repite o usa --workers 1.")
    print("Si no hay credito para CME, el total se cobra a tu tarjeta. Revisa antes de 'submit'.")


def cmd_submit(a):
    if not a.yes:
        sys.exit("Esto COBRA. Corre 'cost' primero y luego repite con --yes")
    c = client(); OUT.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(JOBS.read_text()) if JOBS.exists() else []
    ya = {j["name"] for j in jobs}
    for r in build_requests(a.events, a.with_1s, not a.no_bars):
        if r["name"] in ya:
            print("ya enviado, se omite (no se cobra dos veces):", r["name"]); continue
        j = with_retry(lambda: c.batch.submit_job(**common(r), encoding="dbn",
                       compression="zstd", split_duration="month"), tries=3)
        jobs.append(dict(name=r["name"], id=j["id"]))
        JOBS.write_text(json.dumps(jobs, indent=2))   # guarda tras cada envio
        print("enviado", r["name"], j["id"])


def cmd_fetch(a):
    c = client()
    jobs = json.loads(JOBS.read_text())
    done = {j["id"] for j in c.batch.list_jobs(states="done")}
    for j in jobs:
        if j["id"] not in done:
            print("pendiente", j["name"]); continue
        dest = OUT / j["name"]
        if dest.exists() and any(dest.rglob("*.dbn.zst")):
            print("ya descargado", j["name"]); continue
        files = c.batch.download(job_id=j["id"], output_dir=dest)
        print("bajado", j["name"], len(files), "archivos")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["cost", "submit", "fetch"])
    p.add_argument("--events"); p.add_argument("--with-1s", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--workers", type=int, default=3, help="consultas de costo a la vez")
    p.add_argument("--no-bars", action="store_true", help="solo noticias, sin velas (evita cobrar dos veces)")
    p.add_argument("--pre", type=int, default=30, help="min antes de la noticia")
    p.add_argument("--post", type=int, default=60, help="min despues")
    p.add_argument("--news-schema", default="tbbo", choices=["tbbo", "trades", "mbp-1"])
    a = p.parse_args()
    PRE, POST = pd.Timedelta(minutes=a.pre), pd.Timedelta(minutes=a.post)
    NEWS_SCHEMA = a.news_schema
    {"cost": cmd_cost, "submit": cmd_submit, "fetch": cmd_fetch}[a.cmd](a)
