#!/usr/bin/env bash
# Render paper/paper.md to paper/build/paper.html.
# --final: also fail if any {{placeholder}} token remains.
# Renderer: pandoc if installed, else the embedded Python fallback.
set -euo pipefail
cd "$(dirname "$0")/.."
SRC=paper/paper.md
OUT=paper/build/paper.html
FINAL=0
[ "${1:-}" = "--final" ] && FINAL=1
mkdir -p paper/build
PY=python3
"$PY" -c 1 >/dev/null 2>&1 || PY=python
if command -v pandoc >/dev/null 2>&1; then
  echo "renderer: pandoc"
  pandoc "$SRC" -s --metadata title="Paper 1" -o "$OUT"
else
  echo "renderer: python fallback"
  "$PY" - "$SRC" "$OUT" <<'PYEOF'
import sys, re, html
src, out = sys.argv[1:3]
def inline(s):
    s = html.escape(s)
    s = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', s)
    s = re.sub(r'\*(.+?)\*', r'<em>\1</em>', s)
    s = re.sub(r'`(.+?)`', r'<code>\1</code>', s)
    return re.sub(r'\[(.+?)\]\((.+?)\)', r'<a href="\2">\1</a>', s)
o, para, lst = [], [], False
def flush():
    global para, lst
    if para:
        o.append('<p>' + inline(' '.join(para)) + '</p>'); para = []
    if lst:
        o.append('</ul>'); lst = False
for line in open(src, encoding='utf-8').read().splitlines():
    m = re.match(r'(#{1,6})\s+(.*)', line)
    if m:
        flush(); n = len(m.group(1)); o.append('<h%d>%s</h%d>' % (n, inline(m.group(2)), n))
    elif re.match(r'\s*[-*]\s+', line):
        if para: flush()
        if not lst: o.append('<ul>'); lst = True
        o.append('<li>' + inline(re.sub(r'\s*[-*]\s+', '', line, 1)) + '</li>')
    elif not line.strip():
        flush()
    else:
        para.append(line.strip())
flush()
open(out, 'w', encoding='utf-8').write('<!doctype html><meta charset="utf-8"><title>Paper 1</title>'
  '<body style="max-width:46em;margin:2em auto;font:16px/1.5 serif">' + '\n'.join(o) + '</body>')
PYEOF
fi
echo "built $OUT"
if [ "$FINAL" = 1 ]; then
  if grep -qE '\{\{[^}]*\}\}' "$SRC"; then
    echo "FAIL: unfilled placeholders in $SRC:" >&2
    grep -oE '\{\{[^}]*\}\}' "$SRC" | sort | uniq -c >&2
    exit 1
  fi
  echo "final: no placeholders"
fi
