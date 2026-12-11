#!/bin/bash
# Slow, serial, resumable downloader for USGS tiles (server rate-limits with HTTP 429).
# usage: fetch_usgs.sh links.txt outdir max_files
LINKS=$1; OUT=$2; MAX=${3:-24}; mkdir -p "$OUT"
n=0
while read -r u; do
  [ -z "$u" ] && continue
  f="$OUT/$(basename "$u")"
  n=$((n+1)); [ $n -gt $MAX ] && break
  for try in 1 2 3 4 5 6; do
    code=$(curl.exe -s -L -C - -w '%{http_code}' -o "$f" "$u")
    sz=$(stat -c %s "$f" 2>/dev/null || echo 0)
    if [ "$sz" -gt 1000 ] && { [ "$code" = 200 ] || [ "$code" = 206 ] || [ "$code" = 416 ]; }; then break; fi
    [ "$sz" -lt 1000 ] && rm -f "$f"
    sleep $((60*try))
  done
  sleep 20
done < "$LINKS"
