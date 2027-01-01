"""Fetch the public Turing dataset prefixes in verified resumable ranges."""
import concurrent.futures
import hashlib
from pathlib import Path
import shutil
import time
import urllib.request

WORK = Path(__file__).resolve().parent / "data"
SERVER = "https://comp21storage.z5.web.core.windows.net/comp21/MSFT-TURING-ANNS/"
SIZE = 8_000_000
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def fetch_part(name, url, start, end, total):
    part = WORK / f"{name}.{start}.part"
    expected = end + 1 - start
    if part.is_file() and part.stat().st_size == expected:
        return part
    temporary = part.with_suffix(".tmp")
    for i in range(4):
        try:
            offset = temporary.stat().st_size if temporary.exists() else 0
            if offset > expected:
                raise ValueError("partial download is larger than its range")
            if offset != expected:
                start_at = start + offset
                request = urllib.request.Request(url, headers={"Range": f"bytes={start_at}-{end}"})
                with OPENER.open(request, timeout=35) as response, temporary.open("ab") as outfile:
                    if response.status != 206 or response.headers["Content-Range"] != f"bytes {start_at}-{end}/{total}":
                        raise ValueError(f"Wrong range response: {response.headers['Content-Range']}")
                    shutil.copyfileobj(response, outfile, 64 * 1024)
            if temporary.stat().st_size != expected:
                raise OSError(f"Incomplete range {start}-{end}")
            temporary.replace(part)
            return part
        except (OSError, ValueError):
            if i == 3:
                raise
            time.sleep(i + 1)


def download(pool, name, filename, wanted, total):
    target = WORK / name
    if target.exists() and target.stat().st_size == wanted:
        return target
    futures = [pool.submit(fetch_part, name, SERVER + filename, start,
                           min(start + SIZE, wanted) - 1, total)
               for start in range(0, wanted, SIZE)]
    temporary = target.with_suffix(".assembled")
    with temporary.open("wb") as stream:
        for future in futures:
            path = future.result()
            with path.open("rb") as part:
                shutil.copyfileobj(part, stream)
    temporary.replace(target)
    return target


def main():
    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
        base = download(pool, "base.fbin", "base1b.fbin", 800_000_008, 400_000_000_008)
        query = download(pool, "query.fbin", "query100K.fbin", 4_000_008, 40_000_008)
    records = []
    for p in (base, query):
        digest = hashlib.sha256()
        with p.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        records.append(f"{digest.hexdigest()}  {p.name}\n")
    manifest = WORK / "download.sha256.tmp"
    manifest.write_text("".join(records), encoding="utf-8")
    manifest.replace(WORK / "download.sha256")


if __name__ == "__main__":
    main()
