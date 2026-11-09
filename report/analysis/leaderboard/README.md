# Leaderboard rank evidence

Kaggle competition: Google - Fast or Slow? Predict AI Model Runtime (closed; late submission).

On 2026-11-09, `out/submission_final.csv` (SHA-256 `bcef963b5c441da8ae8aaccc477baa26092210c8fbf9a3813a64aa39599618c5`)
was resubmitted from Chu Gia Han's Kaggle account and scored **0.69644 public / 0.71890 private**,
the same as the original team submission.

The two CSVs are the leaderboard raw data downloaded the same day. Higher scores are better, and late
submissions do not appear on the leaderboard, so rank = (teams with a higher score) + 1:

| Leaderboard | Teams higher | Rank | Relative ranking |
|---|---|---|---|
| Public (used by the course for assessment) | 17 | 18 / 617 | 2.9% |
| Private | 1 | 2 / 617 | 0.3% |

The private rank is for reference only. The course grades on the public leaderboard because a late
submission can be checked against private scores that in-competition teams could not see.

Reproduce: `python report/analysis/leaderboard/compute_rank.py`
