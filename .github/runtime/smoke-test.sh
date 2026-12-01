#!/bin/sh
set -eu

python -m pip check
python -c 'import NCrystal, application.cli; print("NCrystal", NCrystal.__version__)'
nctool --plugins | grep -i Liquids
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
cd "$workdir"
printf 'stop\n' | timeout 30 njoy
