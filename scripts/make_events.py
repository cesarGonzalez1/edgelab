#!/usr/bin/env python3
"""make_events.py - convierte events_et.csv (hora de Nueva York) a events.csv (UTC).

events_et.csv:  fecha,hora_et,nombre      ej: 2026-10-28,14:00,FOMC
Uso:  python make_events.py events_et.csv events.csv
Usa la base de zonas horarias, asi el horario de verano de EE.UU. sale bien solo.
"""
import sys
from zoneinfo import ZoneInfo
import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, comment="#").dropna(how="all")
ny = ZoneInfo("America/New_York")
rows, bad = [], 0
for _, r in df.iterrows():
    local = pd.Timestamp(f"{r['fecha']} {r['hora_et']}").tz_localize(ny, ambiguous="raise")
    if local.weekday() >= 5:
        print("AVISO fin de semana, revisa:", r["fecha"], r["nombre"]); bad += 1
    rows.append((local.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"), r["nombre"]))
out = pd.DataFrame(rows, columns=["event_utc", "name"]).drop_duplicates().sort_values("event_utc")
out.to_csv(dst, index=False)
print(f"{len(out)} eventos escritos en {dst}  ({bad} avisos)")
