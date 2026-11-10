#!/usr/bin/env bash
# Regenerate every figure in docs/figures/ (about 10 minutes on a laptop CPU).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p docs/figures results
for script in plot_training plot_sampling plot_optimisers plot_transformer plot_tsp plot_failure; do
    echo "== $script"
    python "scripts/$script.py"
done
