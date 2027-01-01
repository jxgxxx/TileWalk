#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/data"
base=https://comp21storage.z5.web.core.windows.net/comp21/MSFT-TURING-ANNS
fetch() {
  local name=$1 count=$2 url=$3 last=$(( $2 * 400 + 7 ))
  if [[ -f "$name" ]] && [[ $(stat -c %s "$name") == "$((last+1))" ]]; then return; fi
  curl --noproxy '*' --fail --location --retry 2 --connect-timeout 20 --max-time 900 \
    -H "Range: bytes=0-$last" --max-filesize "$((last+1))" -D "$name.headers" -o "$name.tmp" "$url"
  grep -qi "content-range: bytes 0-$last/" "$name.headers"
  test "$(stat -c %s "$name.tmp")" = "$((last+1))"
  mv "$name.tmp" "$name"
}
fetch base.fbin 2000000 "$base/base1b.fbin"
fetch query.fbin 10000 "$base/query100K.fbin"
sha256sum base.fbin query.fbin > download.sha256
