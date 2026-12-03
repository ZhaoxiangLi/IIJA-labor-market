"""Supplementary Figs. 2 and 3: state maps of annual DOT IIJA outlays and of annual construction employment growth, 2022-2025."""
import os; os.environ['FIGFONT'] = '1.0'
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import *
from style import *
import pandas as pd, numpy as np, pickle
import matplotlib.colors as mcolors
from matplotlib.collections import PolyCollection
from matplotlib.patches import Patch
import spikes

st = spikes.load_states(str(GEO) + '/', read_shp)
m = pd.read_csv(STATE / 'state_year_model_data_48.csv.gz', dtype={'state_fips': str, 'industry_code': str})
st = {k: v for k, v in st.items() if k in set(m.state_fips)}
allp = np.vstack([r for _, (_, rings) in st.items() for r in rings]); MN, MX = allp.min(0), allp.max(0)
YEARS = [2022, 2023, 2024, 2025]

# ---- data
out = m[m.industry_code == '10'][['state_fips', 'state_abbr', 'year', 'outlay_funding_annual_million']]
pl = pd.read_csv(STATE / 'placebo_state_year_employment_2018_2025.csv', dtype={'state_fips': str, 'industry_code': str})
e21 = pl[(pl.industry_code == '23') & (pl.year == 2021)].set_index('state_fips').employment
con = m[m.industry_code == '23'].pivot(index='state_fips', columns='year', values='employment')
gr = pd.DataFrame({y: (con[y] / (e21.reindex(con.index) if y == 2022 else con[y - 1]) - 1) * 100 for y in YEARS})


def draw_maps(fig_name, values, bins, colors, legend_title, labels, missing_label=None):
    cmap = mcolors.ListedColormap(colors); norm = mcolors.BoundaryNorm(bins, cmap.N)
    fig = plt.figure(figsize=(180 * MM, 122 * MM))
    pos = [(0.0, 0.53), (0.5, 0.53), (0.0, 0.10), (0.5, 0.10)]
    for (x0, y0), y, letter in zip(pos, YEARS, 'abcd'):
        ax = fig.add_axes([x0 + 0.01, y0, 0.48, 0.42]); ax.set_axis_off()
        polys, fcs, hatch = [], [], []
        for f, (ab, rings) in st.items():
            v = values.get((f, y), np.nan)
            for r in rings:
                polys.append(r); fcs.append('#E3E3E3' if pd.isna(v) else cmap(norm(v))); hatch.append(pd.isna(v))
        ax.add_collection(PolyCollection([p for p, h in zip(polys, hatch) if not h], facecolors=[c for c, h in zip(fcs, hatch) if not h], edgecolors='white', linewidths=0.35))
        if any(hatch):
            ax.add_collection(PolyCollection([p for p, h in zip(polys, hatch) if h], facecolors='#E3E3E3', edgecolors='white', linewidths=0.35, hatch='/////'))
        ax.set_xlim(MN[0], MX[0]); ax.set_ylim(MN[1], MX[1]); ax.set_aspect('equal')
        ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')
        ax.text(0.06, 1.02, str(y), transform=ax.transAxes, fontsize=7, va='bottom')
    hs = [Patch(fc=c, ec='none', label=l) for c, l in zip(colors, labels)]
    if missing_label: hs.append(Patch(fc='#E3E3E3', ec='white', hatch='/////', label=missing_label))
    fig.legend(handles=hs, loc='lower center', bbox_to_anchor=(0.5, 0.0), ncol=len(hs), fontsize=6.5, frameon=False,
               title=legend_title, title_fontsize=6.5, handlelength=1.6, handleheight=1.0, columnspacing=1.0)
    print(check_layout(fig)); save(fig, str(FIG), fig_name)


ov = {(r.state_fips, r.year): r.outlay_funding_annual_million for r in out.itertuples()}
draw_maps('SuppFig2_outlay_maps', ov, [0, 100, 250, 500, 1000, 2000, 1e9],
          ['#eef1f7', '#d3dbeb', '#b1bfdb', '#8798c3', '#5d73a8', '#3C5488'],
          'Annual DOT IIJA outlays (US$ million)', ['<100', '100–250', '250–500', '500–1,000', '1,000–2,000', '>2,000'])
gv = {(f, y): gr.loc[f, y] for f in gr.index for y in YEARS}
draw_maps('SuppFig3_construction_growth_maps', gv, [-100, -2, 0, 2, 4, 6, 100],
          ['#B5523B', '#E9A88F', '#E4ECF4', '#A9BEDB', '#6A86BA', '#3C5488'],
          'Change in December construction employment from the previous year (%)', ['<−2', '−2 to 0', '0 to 2', '2 to 4', '4 to 6', '>6'],
          missing_label='suppressed')
sd2 = out.rename(columns={'outlay_funding_annual_million': 'outlay_usd_million'}).sort_values(['year', 'state_abbr'])
ab = m[['state_fips', 'state_abbr']].drop_duplicates().set_index('state_fips').state_abbr
sd3 = gr.stack(dropna=False).rename('construction_employment_change_pct').reset_index().rename(columns={'level_1': 'year'})
sd3.columns = ['state_fips', 'year', 'construction_employment_change_pct']; sd3.insert(1, 'state_abbr', sd3.state_fips.map(ab))
pickle.dump({'SuppFig2': sd2.reset_index(drop=True), 'SuppFig3': sd3.sort_values(['year', 'state_abbr']).reset_index(drop=True)}, open(SDIR / 'sd_suppfig_maps.pkl', 'wb'))
print('2025>2022 outlays in', int((out.pivot(index='state_fips', columns='year', values='outlay_funding_annual_million').pipe(lambda d: d[2025] > d[2022])).sum()), 'states')
