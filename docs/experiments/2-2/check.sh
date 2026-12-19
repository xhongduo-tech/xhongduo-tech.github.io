#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
file="$work/两班 日志.txt"
cp ../2-1/orders.txt "$file"
bash report.sh "$file" "$work"
jq -e '. == [["再版",3],["初版",2]]' "$work/report.json"
cp "$work/report.json" "$work/baseline"
printf '\377' > "$file"
if bash report.sh "$file" "$work" 2> "$work/error"; then exit 1; fi
cmp "$work/report.json" "$work/baseline"
test -s "$work/error"
: > "$file"
bash report.sh "$file" "$work"
jq -e '. == []' "$work/report.json"
echo 'report tests passed'
