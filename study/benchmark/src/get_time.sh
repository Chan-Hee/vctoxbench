#!/usr/bin/env bash
set -eu
cd "$W/raw/time"
for s in GSE249377 GSE162855
do
  endpoint="https://ftp.ncbi.nlm.nih.gov/geo/series/$(echo "$s"|cut -c1-6)nnn/$s"
  curl --fail --location --silent --show-error --retry 5 --max-time 180 "$endpoint/suppl/" -o "$s.html"
  for file in soft/"$s"_family.soft.gz $(grep 'href="GSE' "$s.html" |cut -d'"' -f2|sed 's@^@suppl/@')
  do
    dest=$(basename "$file")
    if [[ ! -s "$dest" ]]
    then
      curl --fail --location --silent --show-error --retry 5 --connect-timeout 20 --max-time 600 "$endpoint/$file" -o "$dest.part"
      gzip -t "$dest.part"
      mv "$dest.part" "$dest"
    fi
    sha256sum "$dest"
  done
done
