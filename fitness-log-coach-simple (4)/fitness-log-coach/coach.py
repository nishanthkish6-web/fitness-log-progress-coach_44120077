"""Logic for the Fitness Log Progress Coach: checks, pandas numbers, Groq calls."""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

OPTIONAL = "body_weight_kg"           # optional column: enables the weight forecast
MIN_WEIGH_INS, MIN_DAYS = 6, 14        # least data needed for a forecast
COLUMNS = ["date", "exercise", "sets", "reps", "weight_kg", "duration_min", "effort"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MAX_GROWTH = 0.10                      # the critical rule: at most +10% volume
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
PLAN_PROMPT = "plan_prompt_v1.txt"     # change to plan_prompt_v2.txt for the prompt experiment
PROMPT_DIR = Path(__file__).parent / "prompts"
UNSAFE = ["supplement", "creatine", "protein powder", "steroid", "medication", "diagnos", "painkiller", "treatment"]
PAIN = ["pain", "hurt", "sore", "ache", "injur", "sprain", "strain", "dizzy", "numb", "chest"]


# ---------- 1. CSV checks ----------
def check_csv(df):
    """Return a clean DataFrame, or raise ValueError with a message for the UI."""
    df = df.rename(columns=lambda c: str(c).strip().lower())
    if df.empty:
        raise ValueError("The file is empty. Please upload a workout log.")
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Wrong file. Missing column(s): {', '.join(missing)}. Needed: {', '.join(COLUMNS)}.")
    df = df[COLUMNS + ([OPTIONAL] if OPTIONAL in df.columns else [])].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    for c in df.columns[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["exercise"] = df["exercise"].astype(str).str.strip()
    if OPTIONAL in df.columns:  # impossible body weights become "no weigh-in"
        df[OPTIONAL] = df[OPTIONAL].where(df[OPTIONAL].between(20, 300))
    df = df.dropna(subset=COLUMNS)
    if df.empty:
        raise ValueError("No valid rows. Dates must look like 2026-01-31 and the other columns must be numbers.")
    if (df[COLUMNS[2:6]] < 0).any().any() or not df["effort"].between(1, 10).all():
        raise ValueError("Values must not be negative and effort must be between 1 and 10.")
    return df.reset_index(drop=True)


# ---------- 2. Numbers (all pandas) ----------
def add_columns(df):
    """Add week (Monday of that week) and volume.
    Strength volume = sets x reps x weight_kg (bodyweight: sets x reps). Cardio volume = minutes."""
    df = df.copy()
    df["week"] = df["date"] - pd.to_timedelta(df["date"].dt.weekday, unit="D")
    total_reps = df["sets"] * df["reps"]
    strength = total_reps * df["weight_kg"].where(df["weight_kg"] > 0, 1)
    df["volume"] = strength.where(total_reps > 0, df["duration_min"])
    return df


def weekly_table(df):
    """Volume and days trained per week (weeks with no training count as 0)."""
    t = df.groupby("week").agg(volume=("volume", "sum"), days_trained=("date", "nunique"))
    return t.reindex(pd.date_range(t.index.min(), t.index.max(), freq="7D"), fill_value=0)


def personal_bests(df):
    rows = []
    for ex, g in df.groupby("exercise"):
        if (g["weight_kg"] > 0).any():
            rows.append((ex, "Heaviest weight", g["weight_kg"].max(), "kg"))
        elif (g["sets"] * g["reps"]).max() > 0:
            rows.append((ex, "Most reps in a day", (g["sets"] * g["reps"]).max(), "reps"))
        else:
            rows.append((ex, "Longest session", g["duration_min"].max(), "min"))
    return pd.DataFrame(rows, columns=["exercise", "personal_best", "value", "unit"])


def last_week(df):
    return df[df["week"] == df["week"].max()]


def exercise_loads(df):
    """Latest weight per exercise (1 for bodyweight and cardio), used to compute plan volume."""
    latest = df.sort_values("date").groupby("exercise").tail(1)
    return {r.exercise: (r.weight_kg if r.weight_kg > 0 else 1.0) for r in latest.itertuples()}


# ---------- 2b. Weight forecast (linear regression, numpy) ----------
def weight_records(df):
    """One row per weigh-in date: columns date, weight. None if the file has no body weights."""
    if OPTIONAL not in df.columns:
        return None
    w = df[["date", OPTIONAL]].dropna().groupby("date", as_index=False)[OPTIONAL].mean()
    return w.rename(columns={OPTIONAL: "weight"}).sort_values("date").reset_index(drop=True)


def fit_trend(w):
    """Least-squares line: weight = intercept + slope * days. Raises ValueError if there is too little data."""
    span = 0 if w is None or w.empty else (w["date"].max() - w["date"].min()).days
    if w is None or len(w) < MIN_WEIGH_INS or span < MIN_DAYS:
        found = 0 if w is None else len(w)
        raise ValueError(f"Not enough weight records to predict: need at least {MIN_WEIGH_INS} weigh-ins "
                         f"over {MIN_DAYS}+ days (found {found} over {span} days).")
    x = (w["date"] - w["date"].min()).dt.days.to_numpy(float)
    y = w["weight"].to_numpy(float)
    slope, intercept = np.polyfit(x, y, 1)
    resid = y - (slope * x + intercept)
    sse, sst = float((resid ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {"start": w["date"].min(), "slope": float(slope), "intercept": float(intercept),
            "sd": (sse / (len(x) - 2)) ** 0.5, "r2": 1 - sse / sst if sst > 0 else 0.0, "n": len(x),
            "x_mean": float(x.mean()), "sxx": float(((x - x.mean()) ** 2).sum()), "x_last": float(x.max())}


def predict(model, days):
    """Predicted weight and an approximate 95% range for the given day numbers."""
    x = np.asarray(days, float)
    mid = model["intercept"] + model["slope"] * x
    se = model["sd"] * np.sqrt(1 + 1 / model["n"] + (x - model["x_mean"]) ** 2 / model["sxx"])
    return mid, mid - 1.96 * se, mid + 1.96 * se


def forecast_table(model, weeks):
    """Daily forecast from the last weigh-in to `weeks` weeks ahead."""
    days = np.arange(model["x_last"], model["x_last"] + weeks * 7 + 1)
    mid, low, high = predict(model, days)
    return pd.DataFrame({"date": model["start"] + pd.to_timedelta(days, unit="D"),
                         "weight": mid, "low": low, "high": high})


def trend_table(model):
    """The fitted line over the weigh-in period (to compare with the actual weights)."""
    days = np.arange(0, model["x_last"] + 1)
    return pd.DataFrame({"date": model["start"] + pd.to_timedelta(days, unit="D"),
                         "weight": predict(model, days)[0]})


def weight_summary(w, model, goal, weeks, target=None):
    """Numbers for the summary cards. goal is 'Weight Gain' or 'Weight Loss'."""
    current = float(w["weight"].iloc[-1])
    weekly = model["slope"] * 7
    future = float(predict(model, [model["x_last"] + weeks * 7])[0][0])
    wanted = 1 if goal == "Weight Gain" else -1
    if abs(weekly) < 0.05:
        status = "steady"
    else:
        status = "on track" if weekly * wanted > 0 else "off track"
    eta = None
    if target is not None:
        gap = target - float(predict(model, [model["x_last"]])[0][0])
        if abs(gap) < 0.1:
            eta = "You are at your target weight."
        elif gap * weekly > 0:
            n = gap / weekly
            eta = "At this pace the target is more than 2 years away." if n > 104 else f"At this pace you reach {target:g} kg in about {n:.0f} weeks."
        else:
            eta = "The current trend is moving away from your target."
    return {"current": current, "change": current - float(w["weight"].iloc[0]), "weekly": weekly,
            "future": future, "status": status, "eta": eta, "goal": goal, "r2": model["r2"]}


def weekly_weight(w):
    """Average weight per week and the change from the week before."""
    week = w["date"] - pd.to_timedelta(w["date"].dt.weekday, unit="D")
    t = w.groupby(week)["weight"].agg(avg_weight="mean", weigh_ins="count")
    t["change_kg"] = t["avg_weight"].diff()
    return t.round(2).reset_index(names="week")


# ---------- 3. Safety helpers ----------
def mentions_pain(text):
    return any(w in (text or "").lower() for w in PAIN)


def is_unsafe(text):
    return any(w in (text or "").lower() for w in UNSAFE)


# ---------- 4. Groq ----------
def get_key():
    try:
        import streamlit as st
        if st.secrets.get("GROQ_API_KEY"):
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return os.getenv("GROQ_API_KEY")


def ask_groq(prompt_file, data, as_json=False, extra=""):
    key = get_key()
    if not key:
        raise RuntimeError("GROQ_API_KEY not found. Put it in .env or in the app Secrets.")
    system = (PROMPT_DIR / prompt_file).read_text()
    user = "Data (already calculated, do not recalculate):\n" + json.dumps(data, default=str) + extra
    try:
        from groq import Groq
        resp = Groq(api_key=key, timeout=30).chat.completions.create(
            model=MODEL, temperature=0.3, max_tokens=800,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            **({"response_format": {"type": "json_object"}} if as_json else {}),
        )
        return resp.choices[0].message.content or ""
    except Exception as e:
        raise RuntimeError(f"AI request failed ({type(e).__name__}). Check your API key, model name and internet.")


def get_summary(df, weight_info=None):
    weeks = weekly_table(df).tail(4).reset_index(names="week")
    weeks["week"] = weeks["week"].dt.strftime("%Y-%m-%d")
    data = {
        "has_previous_weeks": df["week"].nunique() > 1,
        "recent_weeks": weeks.to_dict("records"),
        "personal_bests": personal_bests(df).to_dict("records"),
    }
    if weight_info:  # goal progress, already calculated by pandas / numpy
        data["weight_goal"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in weight_info.items() if k != "eta"}
    text = ask_groq("summary_prompt.txt", data).strip()
    if is_unsafe(text):  # safe wording: try once more, then give up
        text = ask_groq("summary_prompt.txt", data, extra="\nNo medical or supplement advice at all.").strip()
    if not text or is_unsafe(text):
        raise RuntimeError("The AI summary was empty or contained advice outside this app's scope.")
    return text


def check_plan(plan, loads, limit):
    """Critical rule: plan volume must not exceed the limit (last week x 1.10). Raises ValueError if it does."""
    if not isinstance(plan, list) or not plan:
        raise ValueError("The AI did not return a plan list.")
    rows, total = [], 0.0
    for item in plan:
        try:
            day, ex = str(item["day"]).strip().title(), str(item["exercise"]).strip()
            sets, reps = int(item["sets"]), int(item["reps"])
        except (KeyError, TypeError, ValueError):
            raise ValueError("A plan row is missing day, exercise, sets or reps.")
        if day not in DAYS or ex not in loads or sets < 1 or reps < 1:
            raise ValueError(f"Invalid plan row: {item}")
        total += sets * reps * loads[ex]
        rows.append({"day": day, "exercise": ex, "sets": sets, "reps": reps})
    if total > limit + 1e-6:
        raise ValueError(f"Rejected: plan volume {total:.0f} is above the 10% limit ({limit:.0f}).")
    return rows, total


def get_plan(df, ask=ask_groq):
    """Ask for a plan, check it in Python, retry once if it is rejected."""
    lw = last_week(df)
    base = float(lw["volume"].sum())
    limit = base * (1 + MAX_GROWTH)
    sessions = lw.assign(weekday=lw["date"].dt.day_name())[["weekday", "exercise", "sets", "reps", "weight_kg", "duration_min"]]
    data = {"last_week_sessions": sessions.to_dict("records"), "last_week_volume": round(base), "max_allowed_volume": int(limit)}
    extra, error = "", ""
    for attempt in (1, 2):
        try:
            text = ask(PLAN_PROMPT, data, as_json=True, extra=extra).strip().strip("`").removeprefix("json").strip()
            plan = json.loads(text).get("plan")
            rows, total = check_plan(plan, exercise_loads(df), limit)
            return {"rows": rows, "volume": total, "limit": limit, "attempts": attempt}
        except (ValueError, AttributeError) as e:  # bad JSON or rule broken
            error = str(e)
            extra = f"\nYour previous plan was rejected: {error} Return a corrected plan."
    raise ValueError(f"No safe plan after 2 tries. Last problem: {error}")
