#!/bin/zsh
set -e
cd "$(dirname "$0")/../.."
[[ -f out/mc/corpus_stage_a.yaml ]] || cp packs/mc/corpus.yaml out/mc/corpus_stage_a.yaml
uv run distilhead corpus packs/mc --sources packs/mc/sources_b.yaml --base out/mc/corpus_stage_a.yaml --out out/mc --target 300 --seed 1 --to-pack
