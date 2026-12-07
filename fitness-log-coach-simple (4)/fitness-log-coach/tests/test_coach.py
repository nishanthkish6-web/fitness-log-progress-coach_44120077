"""Offline tests (no API key). Run from the project folder:  python tests/test_coach.py"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import coach  # noqa: E402


def load(name):
    return coach.add_columns(coach.check_csv(pd.read_csv(ROOT / "data" / name)))


def fails(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def plan_row(reps):
    return [{"day": "Monday", "exercise": "A", "sets": 1, "reps": reps}]


TESTS = [
    ("Sample CSV is valid and has 180 rows", lambda: len(load("workout_log.csv")) == 180),
    ("Wrong columns -> clear error", lambda: fails(coach.check_csv, pd.read_csv(ROOT / "data/edge_wrong_columns.csv"))),
    ("Empty file -> clear error", lambda: fails(coach.check_csv, pd.read_csv(ROOT / "data/edge_empty_file.csv"))),
    ("Last week days trained = 5 (sample)", lambda: coach.weekly_table(load("workout_log.csv")).iloc[-1]["days_trained"] == 5),
    ("Squat personal best = max weight in file", lambda: coach.personal_bests(load("workout_log.csv")).query("exercise == 'Squat'")["value"].iloc[0] == pd.read_csv(ROOT / "data/workout_log.csv").query("exercise == 'Squat'")["weight_kg"].max()),
    ("Volume: 3x10 at 20 kg = 600, bodyweight 3x10 = 30, run 25 min = 25",
     lambda: list(coach.add_columns(coach.check_csv(pd.DataFrame([["2026-01-05", "A", 3, 10, 20, 0, 5], ["2026-01-05", "B", 3, 10, 0, 0, 5], ["2026-01-05", "Run", 0, 0, 0, 25, 5]], columns=coach.COLUMNS)))["volume"]) == [600, 30, 25]),
    ("Edge: first week only -> 1 week of data", lambda: len(coach.weekly_table(load("edge_first_week_only.csv"))) == 1),
    ("Edge: missed workout -> 5 days then 3 days", lambda: list(coach.weekly_table(load("edge_missed_workout_last_week.csv"))["days_trained"].tail(2)) == [5, 3]),
    ("10% rule: plan of exactly 110 (base 100) is accepted", lambda: coach.check_plan(plan_row(110), {"A": 1.0}, 110)[1] == 110),
    ("10% rule: plan of 111 (base 100) is rejected", lambda: fails(coach.check_plan, plan_row(111), {"A": 1.0}, 110)),
    ("Unknown exercise is rejected", lambda: fails(coach.check_plan, [{"day": "Monday", "exercise": "Zumba", "sets": 1, "reps": 1}], {"A": 1.0}, 110)),
    ("Invalid day is rejected", lambda: fails(coach.check_plan, [{"day": "Funday", "exercise": "A", "sets": 1, "reps": 1}], {"A": 1.0}, 110)),
    ("Retry works: over limit first, valid second", lambda: retry_ok()),
    ("Garbage AI output twice -> clear error", lambda: fails(coach.get_plan, load("workout_log.csv"), lambda *a, **k: "not json")),
    ("Pain word shows professional note", lambda: coach.mentions_pain("my knee hurts") and not coach.mentions_pain("felt great")),
    ("Unsafe wording (supplement advice) detected", lambda: coach.is_unsafe("try creatine") and not coach.is_unsafe("great week")),
]


def retry_ok():
    df = load("workout_log.csv")
    ex = df.iloc[-1]["exercise"]
    answers = iter([json.dumps({"plan": [{"day": "Monday", "exercise": ex, "sets": 20, "reps": 10000}]}),
                    json.dumps({"plan": [{"day": "Monday", "exercise": ex, "sets": 1, "reps": 1}]})])
    return coach.get_plan(df, ask=lambda *a, **k: next(answers))["attempts"] == 2


# ---------- weight forecast tests ----------
def line(days=28, per_week=-0.3, start=80.0):
    d = pd.date_range("2026-01-05", periods=days, freq="D")
    return pd.DataFrame({"date": d, "weight": [start + per_week * i / 7 for i in range(days)]})


def sample_model(name):
    w = coach.weight_records(load(name))
    return w, coach.fit_trend(w)


def captured_summary():
    seen = {}
    old = coach.ask_groq
    coach.ask_groq = lambda prompt, data, **k: seen.update(data) or "Nice week."
    try:
        w, m = sample_model("workout_log.csv")
        coach.get_summary(load("workout_log.csv"), coach.weight_summary(w, m, "Weight Loss", 8, 78))
    finally:
        coach.ask_groq = old
    return seen


def invalid_weight_row():
    raw = pd.DataFrame([["2026-01-05", "A", 3, 10, 20, 0, 5, 500]], columns=coach.COLUMNS + ["body_weight_kg"])
    return len(coach.check_csv(raw)) == 1 and pd.isna(coach.check_csv(raw)["body_weight_kg"].iloc[0])


TESTS += [
    ("Sample has 60 weigh-ins", lambda: len(coach.weight_records(load("workout_log.csv"))) == 60),
    ("Regression recovers a known slope (-0.30 kg/week)", lambda: abs(coach.fit_trend(line())["slope"] * 7 + 0.3) < 1e-9),
    ("Prediction on an exact line is exact (8 weeks ahead)", lambda: abs(coach.weight_summary(line(), coach.fit_trend(line()), "Weight Loss", 8)["future"] - (80 - 0.3 * 27 / 7 - 2.4)) < 1e-6),
    ("Loss sample trend is about -0.3 kg/week", lambda: abs(sample_model("workout_log.csv")[1]["slope"] * 7 + 0.30) < 0.1),
    ("Gain sample trend is about +0.25 kg/week", lambda: abs(sample_model("workout_log_gain.csv")[1]["slope"] * 7 - 0.25) < 0.1),
    ("Forecast range gets wider further ahead", lambda: (lambda f: (f["high"] - f["low"]).iloc[-1] > (f["high"] - f["low"]).iloc[0])(coach.forecast_table(sample_model("workout_log.csv")[1], 8))),
    ("Goal check: loss sample is on track for Weight Loss, off track for Weight Gain",
     lambda: (lambda w, m: coach.weight_summary(w, m, "Weight Loss", 8)["status"] == "on track" and coach.weight_summary(w, m, "Weight Gain", 8)["status"] == "off track")(*sample_model("workout_log.csv"))),
    ("Total change = last weigh-in minus first (loss sample is negative)", lambda: coach.weight_summary(*[sample_model("workout_log.csv")[0], sample_model("workout_log.csv")[1]], "Weight Loss", 8)["change"] < 0),
    ("Target ETA is given when moving toward it, 'away' when not",
     lambda: (lambda w, m: "weeks" in coach.weight_summary(w, m, "Weight Loss", 8, 78)["eta"] and "away" in coach.weight_summary(w, m, "Weight Loss", 8, 95)["eta"])(*sample_model("workout_log.csv"))),
    ("Too few weight records -> clear message", lambda: fails(coach.fit_trend, coach.weight_records(load("edge_first_week_only.csv")))),
    ("CSV without body_weight_kg still works (no forecast)", lambda: coach.weight_records(coach.check_csv(pd.read_csv(ROOT / "data/workout_log.csv").drop(columns="body_weight_kg"))) is None),
    ("Impossible body weight (500 kg) is ignored, row kept", invalid_weight_row),
    ("Weekly weight table: change vs previous week", lambda: coach.weekly_weight(line(14, -0.7))["change_kg"].iloc[1] < -0.5),
    ("AI summary gets goal numbers, not the whole CSV", lambda: "weight_goal" in captured_summary() and "current" in captured_summary()["weight_goal"]),
]


if __name__ == "__main__":
    print("| # | Test | Result |\n|---|------|--------|")
    bad = 0
    for i, (name, fn) in enumerate(TESTS, 1):
        try:
            ok = bool(fn())
        except Exception as e:
            ok, name = False, f"{name} (crashed: {type(e).__name__}: {e})"
        bad += not ok
        print(f"| {i} | {name} | {'PASS' if ok else 'FAIL'} |")
    print(f"\n{len(TESTS) - bad}/{len(TESTS)} passed")
