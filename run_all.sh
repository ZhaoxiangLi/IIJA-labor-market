#!/usr/bin/env bash
# Reproduce every estimate, figure and the Source Data workbook from the files in data/.
# Usage (from anywhere):  bash run_all.sh
set -euo pipefail
PY=${PYTHON:-python3}
cd "$(dirname "$0")"
for s in code/analysis/01_state_2sls.py code/analysis/02_state_supplementary.py \
         code/analysis/03_placebo.py code/analysis/04_msa_j2j_2sls.py; do
  echo ">> $s"; "$PY" "$s"
done
for s in fig1 fig2 fig3 fig4 fig5 supp_fig1_framework supp_fig2_3_state_maps supp_fig4_placebo supp_fig5_first_stage supp_fig6_state_robustness supp_fig7_covariate_balance make_source_data; do
  echo ">> code/figures/$s.py"; "$PY" "code/figures/$s.py" > /dev/null
done
echo "Done. Results in output/tables, figures in output/figures (vector files in output/figures/submission), Source Data in output/source_data/Source_Data.xlsx"
