#!/usr/bin/env bash
set -euo pipefail
# Requires ChessLab installed locally; never calls a model API.
out="${1:-outputs/demo}"
chesslab generate --out "$out" --seed 42 --states 16 --mates 12 --plies 8 16 24 40
chesslab validate "$out/cases.jsonl"
chesslab prompts "$out/cases.jsonl" --out "$out/prompts.jsonl"
for strategy in oracle first-legal; do
  chesslab baseline "$out/cases.jsonl" --strategy "$strategy" --out "$out/$strategy.jsonl"
  chesslab grade "$out/cases.jsonl" "$out/$strategy.jsonl" --model "$strategy" --mode oracle --out "$out/$strategy-run.json"
done
chesslab leaderboard "$out/"*-run.json --out "$out/leaderboard.csv"
chesslab leaderboard "$out/"*-run.json --out "$out/dashboard.html"
