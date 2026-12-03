"""Relative paths used by every script. Run scripts from any directory; paths resolve from the repository root."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
STATE, MSA, FIRM, GEO = DATA / 'state', DATA / 'msa', DATA / 'firm', DATA / 'geo'
OUT = ROOT / 'output'
TAB = OUT / 'tables'          # estimation results (csv)
FIG = OUT / 'figures'         # figures (pdf/png; vector set in FIG/'submission')
SDIR = OUT / 'source_data'    # per-figure source data
for p in (TAB, FIG, SDIR):
    p.mkdir(parents=True, exist_ok=True)
