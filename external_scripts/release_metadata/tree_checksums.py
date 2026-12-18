"""Checksum manifest for one released tree: path, size, SHA-256 and MD5 of every file.

Directory listing and hashing both run on a thread pool, after the multi-threaded
os.walk in Satra's fastio gist (fastio.py / fastio_md5.py). Differences from the gist:
files are hashed in chunks (bundle files reach 7.5 GB), SHA-256 and MD5 come from the
same read, symlinks and special files are reported rather than followed, and any error
makes the run fail instead of being printed and skipped.

Writes <out>.tsv (sorted by path) and <out>.summary.json. Prints counts only.
"""

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone

CHUNK = 8 * 1024 * 1024


def scan(path):
    dirs, files, errors = [], [], []
    try:
        with os.scandir(path) as it:
            for entry in it:
                if entry.is_dir(follow_symlinks=False):
                    dirs.append(entry.path)
                elif entry.is_file(follow_symlinks=False):
                    files.append(entry.path)
                else:
                    errors.append((entry.path, "not a regular file or directory"))
    except OSError as e:
        errors.append((path, f"scan failed: {e}"))
    return dirs, files, errors


def list_files(root, threads):
    files, errors = [], []
    with ThreadPoolExecutor(threads) as ex:
        pending = {ex.submit(scan, root)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                dirs, fs, errs = fut.result()
                files.extend(fs)
                errors.extend(errs)
                pending.update(ex.submit(scan, d) for d in dirs)
    return files, errors


def hash_file(path):
    sha, md5 = hashlib.sha256(), hashlib.md5(usedforsecurity=False)
    n = 0
    try:
        before = os.stat(path)
        with open(path, "rb", buffering=0) as fp:
            while chunk := fp.read(CHUNK):
                sha.update(chunk)
                md5.update(chunk)
                n += len(chunk)
        after = os.stat(path)
    except OSError as e:
        return path, None, f"read failed: {e}"
    if (before.st_size, before.st_mtime_ns) != (
        after.st_size,
        after.st_mtime_ns,
    ) or n != after.st_size:
        return path, None, "file changed while being read"
    return path, (n, sha.hexdigest(), md5.hexdigest()), None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", help="tree to checksum (read only)")
    ap.add_argument("out", help="output prefix; writes <out>.tsv and <out>.summary.json")
    ap.add_argument("--threads", type=int, default=16)
    args = ap.parse_args()

    root = os.path.realpath(args.root)
    out_dir = os.path.dirname(os.path.realpath(args.out))
    if out_dir == root or out_dir.startswith(root + os.sep):
        sys.exit("output must be outside the tree being checksummed")
    os.makedirs(out_dir, exist_ok=True)
    started = datetime.now(timezone.utc)
    t0 = time.monotonic()

    paths, errors = list_files(root, args.threads)
    t_list = time.monotonic() - t0
    print(f"listed {len(paths)} files in {t_list:.1f}s, {len(errors)} listing errors", flush=True)

    rows = []
    with ThreadPoolExecutor(args.threads) as ex:
        for i, (path, res, err) in enumerate(ex.map(hash_file, paths), 1):
            if err:
                errors.append((path, err))
            else:
                rows.append((os.path.relpath(path, root), *res))
            if i % 20000 == 0:
                print(f"hashed {i}/{len(paths)}", flush=True)
    rows.sort()
    elapsed = time.monotonic() - t0

    tmp = args.out + ".tsv.tmp"
    with open(tmp, "w") as fh:
        fh.write("path\tsize_bytes\tsha256\tmd5\n")
        for rel, size, sha, md5 in rows:
            fh.write(f"{rel}\t{size}\t{sha}\t{md5}\n")
    os.replace(tmp, args.out + ".tsv")

    with open(__file__, "rb") as fh:
        script_sha = hashlib.sha256(fh.read()).hexdigest()
    summary = {
        "root": root,
        "started_utc": started.isoformat(timespec="seconds"),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": len(rows),
        "total_bytes": sum(r[1] for r in rows),
        "errors": [{"path": os.path.relpath(p, root), "error": e} for p, e in errors],
        "list_seconds": round(t_list, 1),
        "total_seconds": round(elapsed, 1),
        "threads": args.threads,
        "host": platform.node(),
        "python": sys.version.split()[0],
        "script_sha256": script_sha,
    }
    with open(args.out + ".summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    gb = summary["total_bytes"] / 1e9
    print(
        f"hashed {len(rows)} files, {gb:.2f} GB, {elapsed:.1f}s ({gb / max(elapsed, 1e-9):.2f} GB/s), "
        f"{len(errors)} errors",
        flush=True,
    )
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
