#!/usr/bin/env bash
set -eu
cd "$W/raw/xpert"
file=all_drugs_unimol_arr.npy
if [[ ! -s $file ]]; then
  curl -fSL -sS --retry-delay 10 --retry 3 --connect-timeout 30 --max-time 4200 -C - "https://zenodo.org/api/records/17182939/files/$file/content" -o "$file.partial"
  echo "40b90e90b95bd2646e23edabec4a53e6  $file.partial" | md5sum -c -
  mv "$file.partial" "$file"
fi
echo "40b90e90b95bd2646e23edabec4a53e6  $file" | md5sum -c -
