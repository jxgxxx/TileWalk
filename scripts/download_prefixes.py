"""Download only the fbin prefixes used by TileWalk. Each HTTP range is checked."""
import argparse
from pathlib import Path
import struct
import time
import urllib.request

DEEP = 'https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/'
TURING = 'https://comp21storage.z5.web.core.windows.net/comp21/MSFT-TURING-ANNS/'
FILES = {
    'deep-base': (DEEP + 'base.10M.fbin', 1_000_000, 96),
    'deep-query': (DEEP + 'query.public.10K.fbin', 10_000, 96),
    'turing-base': (TURING + 'base1b.fbin', 2_000_000, 100),
    'turing-query': (TURING + 'query100K.fbin', 10_000, 100),
}


def read_range(url, start, end):
    request = urllib.request.Request(url, headers={'Range': f'bytes={start}-{end}'})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                interval = response.headers.get('Content-Range', '')
                if response.status != 206 or not interval.startswith(f'bytes {start}-{end}/'):
                    raise ValueError(f'Unexpected Content-Range {interval} for {url}')
                result = response.read()
                if len(result) != end - start + 1:
                    raise OSError('Truncated range')
                return result
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download(destination, key):
    url, rows, dim = FILES[key]
    size = 8 + 4 * rows * dim
    file = destination / (key + '.fbin')
    temp = file.with_suffix('.partial')
    if not file.exists():
        with temp.open('ab') as f:
            while f.tell() < size:
                data = read_range(url, f.tell(), min(f.tell() + 8_000_000, size) - 1)
                f.write(data)
                print(key, f.tell(), '/', size, flush=True)
    source = file if file.exists() else temp
    with source.open('rb') as f:
        count, width = struct.unpack('<II', f.read(8))
    if count < rows or width != dim or source.stat().st_size != size:
        raise ValueError(f'Check header and byte count of {source}')
    if source == temp:
        temp.replace(file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--dataset', choices=['deep', 'turing'])
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    for key in FILES:
        if not args.dataset or key.startswith(args.dataset):
            download(args.directory, key)
