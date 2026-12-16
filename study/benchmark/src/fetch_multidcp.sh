#!/usr/bin/env bash
set -eu
cd "$W/raw/multidcp"
file=data.tar.gz
if [[ ! -s $file ]];then
 curl -fSL -sS --connect-timeout 40 --speed-limit 1200 --speed-time 180 --max-time 48000 -C - 'https://zenodo.org/api/records/5172809/files/data.tar.gz/content' -o "$file.partial"
 echo "4ec703d444f73a9d5138069241aa2a9f  $file.partial" | md5sum -c -
 mv "$file.partial" "$file"
fi
echo "4ec703d444f73a9d5138069241aa2a9f  $file" | md5sum -c -
tar -tzf "$file" >members.txt
grep -iE 'gene_vector|gene_info|adjusted_ccle|gene_list' members.txt
