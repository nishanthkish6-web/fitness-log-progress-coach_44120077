"""Generate the synthetic sample data in data/. No real personal data is used.

Run:  python generate_data.py
"""
import random
from pathlib import Path

import pandas as pd

random.seed(33)
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)
COLS = ["date", "exercise", "sets", "reps", "weight_kg", "duration_min", "effort"]  # + optional body_weight_kg

START = pd.Timestamp("2026-09-07")  # a Monday
WEEKS = 13
# weekly training days (13 weeks = 3 months); week index 3 has missed workouts (only 2 days)
DAYS_PER_WEEK = [4, 5, 5, 2, 5, 5, 5, 5, 4, 5, 5, 5, 5]
DAY_OFFSETS = {2: [0, 3], 4: [0, 1, 3, 5], 5: [0, 1, 2, 4, 5]}
SESSIONS = [
    [("Squat", 4, 8, 60.0), ("Bench Press", 3, 8, 40.0), ("Push-up", 3, 12, 0.0)],
    [("Deadlift", 3, 5, 80.0), ("Pull-up", 3, 6, 0.0), ("Run", 0, 0, 0.0)],
    [("Squat", 3, 10, 55.0), ("Bench Press", 3, 10, 37.5), ("Run", 0, 0, 0.0)],
    [("Deadlift", 3, 6, 75.0), ("Push-up", 3, 14, 0.0), ("Pull-up", 3, 7, 0.0)],
]


def build() -> pd.DataFrame:
    rows = []
    for w in range(WEEKS):
        for s_idx, off in enumerate(DAY_OFFSETS[DAYS_PER_WEEK[w]]):
            date = START + pd.Timedelta(days=7 * w + off)
            for ex, sets, reps, wt in SESSIONS[s_idx % len(SESSIONS)]:
                if ex == "Run":
                    minutes = 20 + 2 * w + random.choice([0, 2, 4])
                    rows.append([date, ex, 0, 0, 0.0, minutes, random.choice([5, 6, 7])])
                    continue
                wt_now = wt + (2.5 * (w // 3) if wt > 0 else 0)
                reps_now = reps + (1 if (wt == 0 and w % 2 == 1) else 0)
                rows.append([date, ex, sets, reps_now, wt_now, 0, random.choice([6, 7, 7, 8, 9])])
    return pd.DataFrame(rows, columns=COLS)


def add_body_weight(df, start_kg, kg_per_week, seed):
    """One weigh-in per training day (first row of that day), with realistic day-to-day noise."""
    rng = random.Random(seed)  # separate generator, so the workout rows do not change
    df = df.copy()
    df["body_weight_kg"] = float("nan")
    for date in df["date"].unique():
        weeks_in = (date - START).days / 7
        first_row = df.index[df["date"] == date][0]
        df.loc[first_row, "body_weight_kg"] = round(start_kg + kg_per_week * weeks_in + rng.gauss(0, 0.35), 1)
    return df


def main():
    base = build()
    df = add_body_weight(base, start_kg=84.0, kg_per_week=-0.30, seed=77)       # weight loss sample
    gain = add_body_weight(base, start_kg=66.0, kg_per_week=0.25, seed=78)      # weight gain sample
    gain["date"] = gain["date"].dt.strftime("%Y-%m-%d")
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    assert len(df) == 180, len(df)
    df.to_csv(OUT / "workout_log.csv", index=False)
    gain.to_csv(OUT / "workout_log_gain.csv", index=False)

    # --- edge-case files for manual / automated testing ---
    first = df[df["date"] < "2026-09-14"]
    first.to_csv(OUT / "edge_first_week_only.csv", index=False)
    missed = df[df["date"] <= "2026-12-02"]  # last week keeps only 3 of 5 sessions
    missed.to_csv(OUT / "edge_missed_workout_last_week.csv", index=False)
    df.drop(columns=["effort"]).to_csv(OUT / "edge_wrong_columns.csv", index=False)
    pd.DataFrame(columns=COLS + ["body_weight_kg"]).to_csv(OUT / "edge_empty_file.csv", index=False)
    print(f"workout_log.csv: {len(df)} rows; edge-case files written to {OUT}")


if __name__ == "__main__":
    main()
