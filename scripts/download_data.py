"""Download and unpack ESC-50 into data/.

ESC-50 (Piczak 2015): 2,000 five-second clips, 50 classes, 5 official folds.
The dataset is licensed CC BY-NC 3.0, which is why it is downloaded here rather
than committed to the repository.
"""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://codeload.github.com/karolpiczak/ESC-50/tar.gz/refs/heads/master"


def main() -> None:
    data = ROOT / "data"
    data.mkdir(exist_ok=True)
    target = data / "ESC-50-master"
    if target.exists():
        print(f"already present: {target}")
        return
    archive = data / "esc50.tar.gz"
    print(f"downloading {URL}")
    urllib.request.urlretrieve(URL, archive)
    with tarfile.open(archive) as tar:
        tar.extractall(data)
    archive.unlink()
    n = len(list((target / "audio").glob("*.wav")))
    print(f"unpacked {n} clips into {target}")


if __name__ == "__main__":
    main()
