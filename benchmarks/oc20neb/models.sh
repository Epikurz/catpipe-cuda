#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p models
cd models
fetch() {
    local url=$1 digest=$2 name=${1##*/}
    if [[ ! -e "$name" ]]; then
        local tmp
        tmp=$(mktemp .download.XXXXXXXX)
        trap 'rm -f "$tmp"' RETURN
        curl -fL --retry 3 --proto '=https' --proto-redir '=https' "$url" -o "$tmp"
        echo "$digest  $tmp" | sha256sum -c -
        mv "$tmp" "$name"
        trap - RETURN
    fi
    echo "$digest  $name" | sha256sum -c -
}
case "${1:-both}" in
    both|eqv2|turbomace) ;;
    *) echo 'Usage: bash models.sh [eqv2|turbomace|both]' >&2; exit 2 ;;
esac
if [[ ${1:-both} != turbomace ]]; then
    fetch https://dl.fbaipublicfiles.com/opencatalystproject/models/2023_06/oc20/s2ef/eq2_31M_ec4_allmd.pt cd0633ce0f02140cb8a18fe8704a7736dd09d8fb536619ae4a0ccdd8a57c50ea
fi
if [[ ${1:-both} != eqv2 ]]; then
    fetch https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-pbe-omat-ft.model e618ad582b84239905b9c3b77ce6e9ce111b0ecd1533223a1a6aac7a696b8aa0
    echo 'Export this checkpoint with turbomace-export as described in README.md.'
fi
