"""Download the monthly CPS files from the Census Bureau and keep the columns used here."""
import gzip
import io
import sys
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://www2.census.gov/programs-surveys/cps/datasets/{y}/basic/{m}{yy:02d}pub.dat.gz"
MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
OUT = Path(__file__).resolve().parents[1] / "data" / "months"

# (first, last) character of each field. The layout is the same from 2015 to 2026.
FIELDS = {"month": (16, 17), "year": (18, 21), "age": (122, 123), "sex": (129, 130),
          "educ": (137, 138), "status": (180, 181), "earn": (527, 534), "earn_weight": (603, 612),
          "weight": (846, 855), "occ": (860, 863), "why": (412, 413)}
IDS = {"hh1": (1, 15), "hh2": (71, 75), "line": (147, 148)}


def parse(raw):
    rows = raw.split(b"\n")[:-1]
    width = 900
    text = np.array([r[:width] for r in rows], dtype=f"S{width}")
    grid = np.frombuffer(text.tobytes(), dtype=np.uint8).reshape(len(rows), width)

    def number(a, b):
        """Parse a fixed-width integer column."""
        c = grid[:, a - 1:b].astype(np.int64)
        digit = (c >= 48) & (c <= 57)
        value = np.zeros(len(c), np.int64)
        for k in range(c.shape[1]):
            value = np.where(digit[:, k], value * 10 + c[:, k] - 48, value)
        return np.where((c == 45).any(axis=1), -value, value)

    d = pd.DataFrame({k: number(*v) for k, v in FIELDS.items()})
    ids = np.concatenate([grid[:, a - 1:b] for a, b in IDS.values()], axis=1)
    ids = np.pad(ids, ((0, 0), (0, 24 - ids.shape[1]))).copy().view(np.uint64)
    d["person"] = pd.util.hash_pandas_object(pd.DataFrame(ids), index=False)
    d["weight"] /= 1e4
    d["earn_weight"] /= 1e4
    d["earn"] /= 100
    return d[(d["age"] >= 16) & (d["status"] > 0)]


def unpack(blob):
    if blob[:2] == b"PK":  # some .gz files on the server are zips
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            return z.read(z.namelist()[0])
    return gzip.decompress(blob)


def month(job):
    y, m = job
    path = OUT / f"{y}-{m + 1:02d}.parquet"
    if path.exists():
        return f"{path.stem} kept"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(URL.format(y=y, m=MONTHS[m], yy=y % 100), timeout=90) as r:
                d = parse(unpack(r.read()))
            d.to_parquet(path)
            return f"{path.stem} {len(d)}"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return f"{path.stem} not published"
            time.sleep(3 * 2 ** attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError, EOFError):
            time.sleep(3 * 2 ** attempt)
    return f"{path.stem} FAILED"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    first, last = (int(a) for a in (sys.argv[1:3] or (2015, 2026)))
    jobs = [(y, m) for y in range(first, last + 1) for m in range(12)]
    with ProcessPoolExecutor(4) as pool:
        for line in pool.map(month, jobs):
            print(line, flush=True)
