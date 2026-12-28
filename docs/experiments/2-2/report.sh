#!/usr/bin/env bash
set -euo pipefail
umask 077
if (( $# != 2 )); then
    printf '用法: bash report.sh 输入文件 输出目录\n' >&2
    exit 2
fi
source_file=$1
out=$2
if [[ ! -f "$source_file" || ! -r "$source_file" || ! -d "$out" || -d "$out/report.json" ]]; then
    printf '请检查输入文件与报告目录\n' >&2
    exit 2
fi
tmp=$(mktemp "$out/.report.XXXXXX")
trap 'rm -f -- "$tmp"' EXIT
book-count --log -k 2 -- "$source_file" |
    jq -sce 'if length == 1 then .[0] else error("expected one report") end |
          if type == "array" and length <= 2 and
          all(.[]; type == "array" and length == 2 and
          (.[0] | type == "string" and length > 0) and
          (.[1] | type == "number" and . > 0 and floor == .))
          and (length < 2 or (.[0][0] != .[1][0] and .[0][1] >= .[1][1]))
          then . else error("unexpected report") end' > "$tmp"
mv -f -- "$tmp" "$out/report.json"
