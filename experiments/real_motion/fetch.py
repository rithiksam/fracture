"""Download MR-ART from OpenNeuro, or FastSurfer's checkpoints.

    python fetch.py                T1 scans, sidecars, ratings and MRIQC table (4.5 GB)
    python fetch.py --fastsurfer   the three network checkpoints (67 MB)

Files are checked against the sizes and MD5s their hosts publish. Finished files are
skipped, so an interrupted download resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import data
from fastsurfer import CHECKPOINTS

BUCKET = "https://s3.amazonaws.com/openneuro.org"
DATASET = "ds004173"
EXTRA = {"derivatives/scores.tsv", "participants.tsv", "dataset_description.json", "README", "derivatives/mriqc-0.16.1/group_T1w.tsv"}  # fmt: skip
#: Published by FastSurfer in FastSurferCNN/config/checkpoint_paths.yaml.
CHECKPOINT_MD5 = {
    "aparc_vinn_axial_v2.0.0.pkl": "f16e78dd069eed2ec659674e0fdb697b",
    "aparc_vinn_coronal_v2.0.0.pkl": "fa699af3d60ca9ee06950e62ed04c288",
    "aparc_vinn_sagittal_v2.0.0.pkl": "f28ab87df75492ad91f9ff5e49a2583c",
}
CHECKPOINT_URL = "https://zenodo.org/records/10390573/files/"


def listing() -> list[tuple[str, int, str]]:
    """``(path in the dataset, size, md5)`` of every file to fetch."""
    rows, token = [], None
    while True:
        query = {"list-type": "2", "prefix": f"{DATASET}/"}
        if token:
            query["continuation-token"] = token
        text = urllib.request.urlopen(f"{BUCKET}?{urllib.parse.urlencode(query)}").read().decode()
        for key, etag, size in re.findall(r"<Key>([^<]+)</Key><LastModified>[^<]+</LastModified><ETag>([^<]+)</ETag><Size>(\d+)", text):  # fmt: skip
            name = key.removeprefix(f"{DATASET}/")
            scan = "/anat/" in name and name.startswith("sub-") and (name.endswith("_T1w.nii.gz") or name.endswith("_T1w.json"))  # fmt: skip
            if scan or name in EXTRA or name.endswith("_scans.tsv"):
                rows.append((name, int(size), etag.replace("&quot;", "").strip('"')))
        found = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", text)
        if not found:
            return rows
        token = found.group(1)


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def get(url: str, target: Path, size: int | None, checksum: str | None) -> str:
    # An S3 ETag is the MD5 unless the upload came in parts, which its "-" shows.
    usable = checksum if checksum and "-" not in checksum else None
    if target.exists() and (size is None or target.stat().st_size == size) and (usable is None or md5(target) == usable):  # fmt: skip
        return "kept"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    urllib.request.urlretrieve(url, partial)
    if usable and md5(partial) != usable:
        partial.unlink()
        raise ValueError(f"{target.name}: checksum does not match")
    partial.rename(target)
    return "fetched"


def main(fastsurfer: bool) -> None:
    if fastsurfer:
        for name, checksum in CHECKPOINT_MD5.items():
            print(name, get(CHECKPOINT_URL + name, CHECKPOINTS / name, None, checksum))
        return
    files = listing()
    print(f"{len(files)} files, {sum(s for _, s, _ in files) / 1e9:.1f} GB")
    with ThreadPoolExecutor(6) as pool:
        jobs = [
            pool.submit(get, f"{BUCKET}/{DATASET}/{n}", data.ROOT / n, s, c) for n, s, c in files
        ]
        outcomes = [job.result() for job in jobs]
    print({o: outcomes.count(o) for o in set(outcomes)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fastsurfer", action="store_true")
    main(parser.parse_args().fastsurfer)
