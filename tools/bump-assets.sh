#!/usr/bin/env bash
# Cache-bust assets/work.css and assets/work.js in index.html with a content hash.
set -euo pipefail
cd "$(dirname "$0")/.."

css=$(sha256sum assets/work.css | cut -c1-8)
js=$(sha256sum assets/work.js | cut -c1-8)

for ref in 'href="assets/work\.css' 'src="assets/work\.js'; do
  n=$(grep -c "$ref\(?v=[^\"]*\)\?\"" index.html || true)
  if [ "$n" != 1 ]; then
    echo "error: expected exactly one reference matching $ref in index.html, found $n" >&2
    exit 1
  fi
done

sed -i \
  -e "s|href=\"assets/work\.css\(?v=[^\"]*\)\?\"|href=\"assets/work.css?v=$css\"|" \
  -e "s|src=\"assets/work\.js\(?v=[^\"]*\)\?\"|src=\"assets/work.js?v=$js\"|" \
  index.html

echo "work.css ?v=$css"
echo "work.js  ?v=$js"
