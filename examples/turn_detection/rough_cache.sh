#!/bin/bash
# Refresh a private local input cache while the upstream copy fills.
set -eu
source_uri=${1%/}
root=$2
mkdir -p "$root/raw"
while true; do
    gcloud storage rsync --recursive --no-clobber "$source_uri/raw" "$root/raw" || { sleep 30; continue; }
    if test -f "$root/raw/manifest.json"; then
        gcloud storage rsync --recursive --no-clobber "$source_uri/raw" "$root/raw"
        test "$(find "$root/raw/train" -name '*.npz' | wc -l)" -eq 1928
        echo "Audio cache complete"
        exit 0
    fi
    sleep 45
done
