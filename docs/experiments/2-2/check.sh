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
# 在测试的临时目录放一份可控制输出的上游，生产脚本仍照常调用 book-count。
mkdir "$work/bin"
cat > "$work/bin/book-count" <<'STUB'
#!/usr/bin/env bash
printf '%s' "$EXAMPLE"
exit "$RESULT"
STUB
chmod 700 "$work/bin/book-count"
check_rejection() {
    local payload=$1 status=$2
    if EXAMPLE="$payload" RESULT="$status" PATH="$work/bin:$PATH" \
        bash report.sh "$file" "$work" 2> "$work/error"; then
        printf '错误地接受了上游状态 %s 和输出 <%s>\n' "$status" "$payload" >&2
        exit 1
    fi
    cmp "$work/report.json" "$work/baseline"
    if compgen -G "$work/.report.*" >/dev/null; then
        printf '残留未发布的临时文件\n' >&2
        exit 1
    fi
}
check_rejection '[["初版",1]]' 7
check_rejection '' 0
check_rejection '[] []' 0
check_rejection '[["再版",0]]' 0
check_rejection '[["",1]]' 0
check_rejection '[["再版",3],["再版",2]]' 0
check_rejection '[["再版",1],["初版",2]]' 0
printf '%s\n' '再版 初版' > "$file"
bash report.sh "$file" "$work"
jq -e '. == [["再版",1],["初版",1]]' "$work/report.json"
: > "$file"
bash report.sh "$file" "$work"
jq -e '. == []' "$work/report.json"
echo 'report tests passed'
