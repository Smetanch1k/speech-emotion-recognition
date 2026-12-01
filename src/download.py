"""Download and unpack the RAVDESS speech subset (Zenodo record 1188976)."""
from __future__ import annotations

import urllib.request
import zipfile

from . import config as C

URL = "https://zenodo.org/records/1188976/files/Audio_Speech_Actors_01-24.zip?download=1"
ARCHIVE = C.ROOT / "data" / "ravdess.zip"


def main() -> None:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not ARCHIVE.exists():
        print("downloading RAVDESS (~200 MB) ...", flush=True)
        urllib.request.urlretrieve(URL, ARCHIVE)
    print("unpacking ...", flush=True)
    with zipfile.ZipFile(ARCHIVE) as zf:
        zf.extractall(C.DATA_DIR)
    print(f"ready: {C.DATA_DIR}")


if __name__ == "__main__":
    main()
