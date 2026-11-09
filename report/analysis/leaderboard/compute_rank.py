"""Rank of our late submission on the downloaded Kaggle leaderboards.

python report/analysis/leaderboard/compute_rank.py
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
OURS = {"public": 0.69644, "private": 0.71890}

for board, score in OURS.items():
    with open(HERE / f"{board}_leaderboard_2026-11-09.csv", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    above = sum(float(r["Score"]) > score for r in rows)
    rank = above + 1
    print(f"{board}: score {score}, {above} of {len(rows)} teams higher -> "
          f"rank {rank}/{len(rows)} = {100 * rank / len(rows):.1f}%")
