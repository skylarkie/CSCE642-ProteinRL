#!/usr/bin/env bash
# Download the two source data files into $GB1RL_GROUP_DIR/data_raw.
# Both are public; neither is redistributed in this repository.
set -euo pipefail
G="${GB1RL_GROUP_DIR:-/scratch/project/prj-02-mol-cell-reasoning-fm/yifanz-csce642}"
RAW="$G/data_raw"
mkdir -p "$RAW/pg_extract"

# Primary oracle: Wu et al. (2016) eLife Supplementary Dataset 1.
if [ ! -f "$RAW/elife-16965-supp1-v4.xlsx" ]; then
  curl -L -o "$RAW/elife-16965-supp1-v4.xlsx" \
    "https://cdn.elifesciences.org/articles/16965/elife-16965-supp1-v4.xlsx"
fi

# Cross-check: ProteinGym v1.1 substitution DMS assays (43 MB zip).
if [ ! -f "$RAW/pg_extract/SPG1_STRSG_Wu_2016.csv" ]; then
  curl -L -o "$RAW/proteingym_subs.zip" \
    "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.1/DMS_ProteinGym_substitutions.zip"
  unzip -o -j "$RAW/proteingym_subs.zip" \
    "DMS_ProteinGym_substitutions/SPG1_STRSG_Wu_2016.csv" -d "$RAW/pg_extract/"
  rm -f "$RAW/proteingym_subs.zip"
fi

curl -L -o "$RAW/DMS_substitutions_reference.csv" \
  "https://raw.githubusercontent.com/OATML-Markslab/ProteinGym/main/reference_files/DMS_substitutions.csv"

echo "data in $RAW"
