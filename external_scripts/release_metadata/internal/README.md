# Internal input scripts

These scripts make the public inputs listed under "Internal inputs" in `../INPUTS.md`. They are here so that how
each input was made is on record. **Their inputs are not public**, so nobody outside the release team can run
them; the crates never need them, because their outputs are committed in `releases/<version>/`.

| Script | Reads (internal) | Writes (public, in the release folder) |
|---|---|---|
| `extract_release_inputs.py` | the crate-text review file; the consortium author workbook | `crate_text/<crate>.json`, `authors.json` |
| `derive_unreleased_hashes.py` | checksum manifests of the internal trees (below) | the SHA-256 of each `unreleased` entry, copied by hand into `provenance.json` |

Make the manifests with `tree_checksums.py`, one per internal tree, all in one folder, named as
`derive_unreleased_hashes.py` expects (`configs_<cohort>_<tier>`, `recording_review_adult`, `source_audio`,
`bids_adult`, `bids_pediatric`, `deid_registered_adult`, `deid_registered_pediatric`):

    python -I ../tree_checksums.py <tree> <manifest folder>/<name>
    python -I derive_unreleased_hashes.py <manifest folder> <out.json>

What each unreleased SHA-256 is: the SHA-256 of a checksum manifest (`tree_checksums.py` format: header, then one
row per file sorted by path: path, size, SHA-256, MD5). A whole tree uses its own manifest; a subset (feature files,
quality metrics, one cohort's part of the source audio) gets a manifest of only its rows, written next to the
others. The REDCap export's SHA-256 is that of the export file itself (`sha256sum`).

Keep the inputs and the outputs that name internal locations (the manifests and `derive_unreleased_hashes.py`'s
JSON) outside this repository.
