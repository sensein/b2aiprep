# Internal input scripts

These scripts make the public inputs listed under "Internal inputs" in `../INPUTS.md`. They are here so that how
each input was made is on record. **Their inputs are not public**, so nobody outside the release team can run
them; the crates never need them, because their outputs are committed in `releases/<version>/`.

| Script | Reads (internal) | Writes (public, in the release folder) |
|---|---|---|
| `extract_release_inputs.py` | the crate-text review file; the consortium author workbook | `crate_text/<crate>.json`, `authors.json` |
| `derive_unreleased_hashes.py` | checksum manifests of the internal trees (below) | the SHA-256 of each `unreleased` entry, copied by hand into `provenance.json` |

## Crate text and authors

    python -I extract_release_inputs.py --answers REVIEW.json --authors-xlsx AUTHORS.xlsx --release ../releases/<version>

The input formats are in the script's docstring. It rewrites every `crate_text/<crate>.json` and `authors.json`
from scratch, so an edit made by hand in `crate_text/` is lost unless it is also in the review file. One exception:
a crate text that already has `citeAs` (the registered crates, whose `citation` and `citeAs` are copied by hand
from PhysioNet's version page) keeps both. Rebuild the crates afterward (`../README.md`).

## Unreleased SHA-256s

Make the manifests with `tree_checksums.py`, one per internal tree, all in one folder, named as
`derive_unreleased_hashes.py` expects (`configs_<cohort>_<tier>`, `recording_review_adult`, `source_audio`,
`bids_adult`, `bids_pediatric`, `deid_registered_adult`, `deid_registered_pediatric`):

    python -I ../tree_checksums.py <tree> <manifest folder>/<name>
    python -I derive_unreleased_hashes.py <manifest folder> <out.json>

What each unreleased SHA-256 is: the SHA-256 of a checksum manifest (`tree_checksums.py` format: header, then one
row per file sorted by path: path relative to the tree's root, size, SHA-256, MD5). Because the paths are relative,
the hash does not depend on where the tree sits. A whole tree uses its own manifest; a subset gets a manifest of
only its rows, written next to the others as `<manifest>__<entry>__<crate key>.tsv`. The subsets, as `SPEC` in the
script selects them by path:

- feature files: rows ending in `.pt`;
- quality metrics: `audio_quality_metrics.tsv` and `.json` at the tree's root;
- one cohort's part of the source audio: the source-audio export has one top-level folder per collection site,
  and the pediatric cohort is the site folder set in `PEDIATRIC_SITE_FOLDER`; the adult cohort is every other
  folder. The script holds a placeholder there: set the real folder name locally before running, and don't
  commit it.

The REDCap export's SHA-256 is that of the export file itself (`sha256sum`).

Keep the inputs and the outputs that name internal locations (the manifests and `derive_unreleased_hashes.py`'s
JSON) outside this repository.
