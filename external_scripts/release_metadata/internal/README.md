# Internal input scripts

These scripts make the public inputs listed under "Internal inputs" in `../INPUTS.md`. They are here so that how
each input was made is on record. **Their inputs are not public**, so nobody outside the release team can run
them; the crates never need them, because their outputs are committed in `releases/<version>/`.

| Script | Reads (internal) | Writes (public, in the release folder) |
|---|---|---|
| `extract_release_inputs.py` | the crate-text review file; the consortium author workbook | `crate_text/<crate>.json`, `authors.json` |
| `unreleased_hashes/hash_tree_job.sh` | the internal trees listed in a `trees.tsv` kept outside the repo | checksum manifests (internal) |
| `unreleased_hashes/derive_hashes.py` | those manifests | the SHA-256 of each `unreleased` entry, copied by hand into `provenance.json` |

What each unreleased SHA-256 is: the SHA-256 of a checksum manifest (`tree_checksums.py` format: header, then one
row per file sorted by path: path, size, SHA-256, MD5). A whole tree uses its own manifest; a subset (feature files,
quality metrics, one cohort's part of the source audio) gets a manifest of only its rows, written next to the
others. The REDCap export's SHA-256 is that of the export file itself (`sha256sum`).

Keep the inputs and the outputs that name internal locations (`trees.tsv`, the manifests, `derive_hashes.py`'s
JSON) outside this repository.
