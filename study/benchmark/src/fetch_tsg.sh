#!/usr/bin/env bash
set -eu
cd "$W/raw/tsg"
path=KPGT_emb2304.pickle
if [[ ! -e $path ]]; then
 curl -fSL -sS --connect-timeout 30 --max-time 900 --retry 2 -C - "https://github.com/myzhengSIMM/TranSiGen/releases/download/v1.0/$path" -o "$path.partial"
 echo "61b2a1337c8313ecbcb95e9f797ea12caeb5d94fefc2697af810c5955ae962f4  $path.partial"| sha256sum -c -
 mv "$path.partial" "$path"
fi
echo "61b2a1337c8313ecbcb95e9f797ea12caeb5d94fefc2697af810c5955ae962f4  $path"|sha256sum -c -
