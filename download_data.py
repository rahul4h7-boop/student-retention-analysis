"""Fetch the student-outcomes dataset (not committed to the repo).

UCI ML Repository #697, 'Predict Students' Dropout and Academic Success' (CC BY 4.0).
Realinho, Machado, Baptista & Martins (2022), Data 7(11):146.
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip"
DEST = Path("data/raw")


def main() -> None:
    target = DEST / "data.csv"
    if target.exists():
        print(f"have {target}")
        return
    DEST.mkdir(parents=True, exist_ok=True)
    print("downloading UCI dataset 697 ...")
    with urllib.request.urlopen(URL) as r:
        blob = r.read()
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = z.namelist()
        assert names == ["data.csv"], f"unexpected archive contents: {names}"
        z.extract("data.csv", DEST)
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
