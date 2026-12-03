#!/bin/bash
# Checksum manifest of one internal tree (SLURM array task i = data row i+1 of TREES). Read only on the tree.
# Writes $OUT_DIR/<name>.tsv and <name>.summary.json with ../../tree_checksums.py; derive_hashes.py then turns
# the manifests into the `unreleased` SHA-256s of provenance.json.
#
# TREES: a tab-separated file kept outside this repository (it names internal locations), header "name<TAB>path",
# one row per tree. The names derive_hashes.py expects:
#   configs_<cohort>_<tier>             release configuration of each crate (4 rows)
#   recording_review_adult              recording-review output
#   source_audio                        source audio export (adult and pediatric; split by derive_hashes.py)
#   bids_adult, bids_pediatric          trees before de-identification (also give feature files, quality metrics)
#   deid_registered_adult, deid_registered_pediatric   de-identified registered trees
#
#   sbatch --array=0-9 --export=ALL,TREES=<trees.tsv>,OUT_DIR=<dir>,PYTHON=<python> hash_tree_job.sh
#   Submit from this folder (the script finds tree_checksums.py from it). Submit --array=0 first as a
#   canary; add your partition, time and log options.
#SBATCH --job-name=rocrate_unreleased_hash
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G

set -euo pipefail

TREES=${TREES:?set TREES to the trees.tsv file}
OUT_DIR=${OUT_DIR:?set OUT_DIR to the manifest folder (internal)}
PYTHON=${PYTHON:-python}
HERE=${SLURM_SUBMIT_DIR:-$(dirname "$0")}
read -r NAME ROOT < <(awk -F'\t' -v i="$((SLURM_ARRAY_TASK_ID + 2))" 'NR == i {print $1, $2}' "$TREES")
[[ -n "${NAME:-}" && -d "$ROOT" ]] || { echo "no tree for task $SLURM_ARRAY_TASK_ID"; exit 2; }
export TMPDIR=${TMPDIR:-$OUT_DIR/tmp}
mkdir -p "$OUT_DIR" "$TMPDIR"
echo "name=$NAME host=$(hostname) start=$(date -u +%FT%TZ)"
"$PYTHON" -I "$HERE/../../tree_checksums.py" "$ROOT" "$OUT_DIR/$NAME" --threads "${SLURM_CPUS_PER_TASK:-16}"
echo "end=$(date -u +%FT%TZ)"
