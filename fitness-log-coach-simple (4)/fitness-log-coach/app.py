"""Fitness Log Progress Coach - run with: streamlit run app.py"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

import coach

DATA = Path(__file__).parent / "data"
SAMPLES = {"Sample: weight loss journey": "workout_log.csv", "Sample: weight gain journey": "workout_log_gain.csv"}

st.set_page_config(page_title="Fitness Log Progress Coach", page_icon="🏋️", layout="wide")
st.title("🏋️ Fitness Log Progress Coach")
st.caption("Track workouts and body weight, see where your trend is heading and get a safe plan. Not medical advice.")

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    sample = st.selectbox("Sample data (loads automatically)", list(SAMPLES))
    file = st.file_uploader("Or upload your own CSV", type=")
    st.caption("An uploaded file replaces the sample.")
    goal = st.radio("Your fitness goal", ["Weight Loss", "Weight Gain"], horizontal=True)
    weeks = st.slider("Predict ahead (weeks)", 2, 12, 8)
    st.divider()
    st.caption("CSV columns: " + ", ".join(coach.COLUMNS) + f" (optional: {coach.OPTIONAL})")
    st.caption(f"AI model: {coach.MODEL}")

# ---------------- load data (updates automatically when the file or sample changes) ----------------
try:
    if file is not None:
        raw, source = pd.read_csv(file), f"your file ({file.name})"
    else:
        raw, source = pd.read_csv(DATA / SAMPLES[sample]), sample.lower()
    df = coach.add_columns(coach.check_csv(raw))
except pd.errors.EmptyDataError:
    st.error("The file is empty. Please upload a workout log.")
    st.stop()
except ValueError as e:
    st.error(str(e))
    st.stop()
except Exception:
    st.error("That file could not be read as a CSV. Please check the format.")
    st.stop()

st.success(f"Showing {source}: {len(df)} rows, {df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}")
with st.expander("📄 Workout data", expanded=True):
    st.dataframe(df[coach.COLUMNS + ([coach.OPTIONAL] if coach.OPTIONAL in df.columns else [])], height=220)

tab_weight, tab_workout, tab_ai = st.tabs(["⚖️ Weight forecast", "🏋️ Workout progress", "🤖 AI coach"])
weight_info = None  # filled in below, also used by the AI coach


def weight_chart(w, model, forecast, target):
    """Interactive chart: actual weights, fitted trend, forecast with its 95% range and the target line."""
    color = alt.Color("series:N", legend=alt.Legend(title=None, orient="top"),
                      scale=alt.Scale(domain=["Actual", "Trend", "Predicted"], range=["#2E86DE", "#9AA5B1", "#F39C12"]))
    x, y = alt.X("date:T", title=None), alt.Y("weight:Q", title="Weight (kg)", scale=alt.Scale(zero=False))
    actual = alt.Chart(w.assign(series="Actual")).mark_line(point=True).encode(
        x=x, y=y, color=color, tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("weight:Q", title="Weight", format=".1f")])
    trend = alt.Chart(coach.trend_table(model).assign(series="Trend")).mark_line(strokeDash=[4, 4]).encode(x=x, y=y, color=color)
    pred = alt.Chart(forecast.assign(series="Predicted")).mark_line(strokeDash=[6, 3]).encode(
        x=x, y=y, color=color,
        tooltip=[alt.Tooltip("date:T", title="Date"), alt.Tooltip("weight:Q", title="Predicted", format=".1f"),
                 alt.Tooltip("low:Q", title="Low", format=".1f"), alt.Tooltip("high:Q", title="High", format=".1f")])
    band = alt.Chart(forecast).mark_area(opacity=0.18, color="#F39C12").encode(
        x=alt.X("date:T"), y=alt.Y("low:Q", scale=alt.Scale(zero=False), title="Weight (kg)"), y2="high:Q")
    goal_line = alt.Chart(pd.DataFrame({"target": [target]})).mark_rule(color="#2ECC71", strokeDash=[2, 2]).encode(
        y=alt.Y("target:Q", scale=alt.Scale(zero=False)))
    return alt.layer(band, trend, actual, pred, goal_line).properties(width="container", height=380).interactive()


# ---------------- tab 1: weight forecast ----------------
with tab_weight:
    w = coach.weight_records(df)
    model = None
    if w is None or w.empty:
        st.info(f"No body weights found. Add a `{coach.OPTIONAL}` column (kg, one value per weigh-in) to see the forecast.")
    else:
        try:
            model = coach.fit_trend(w)
        except ValueError as e:
            st.info(str(e))
    if model is not None:
        current = float(w["weight"].iloc[-1])
        target = st.number_input("Target weight (kg)", 20.0, 300.0, round(current + (3 if goal == "Weight Gain" else -3), 1), 0.5)
        s = coach.weight_summary(w, model, goal, weeks, target)
        weight_info = s
        good = "normal" if goal == "Weight Gain" else "inverse"  # green = moving the way the goal wants

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Current weight", f"{s['current']:.1f} kg")
        c2.metric(f"Predicted in {weeks} weeks", f"{s['future']:.1f} kg", f"{s['future'] - s['current']:+.1f} kg", delta_color=good)
        c3.metric("Total gained" if s["change"] >= 0 else "Total lost", f"{abs(s['change']):.1f} kg")
        c4.metric("Weekly progress", f"{s['weekly']:+.2f} kg/week")

        if s["status"] == "on track":
            st.success(f"Your trend matches your goal ({goal.lower()}).")
        elif s["status"] == "off track":
            st.warning(f"Your trend is going the opposite way to your goal ({goal.lower()}).")
        else:
            st.info("Your weight is steady at the moment.")
        if s["eta"]:
            st.write(s["eta"])
        if abs(s["weekly"]) > 1.0:
            st.warning("Your weight is changing by more than 1 kg per week. If this is not planned, please consult a doctor or qualified professional.")

        st.altair_chart(weight_chart(w, model, coach.forecast_table(model, weeks), target))
        st.caption(f"Forecast = straight-line (linear regression) fitted to {model['n']} weigh-ins, R² = {s['r2']:.2f}. "
                   "The shaded area is an approximate 95% range. Real progress can differ; this is a simple trend, not a guarantee. "
                   "Drag to pan and scroll to zoom the chart.")
        with st.expander("Weekly progress table"):
            st.dataframe(coach.weekly_weight(w), hide_index=True)

# ---------------- tab 2: workout progress ----------------
with tab_workout:
    weekly = coach.weekly_table(df)
    if len(weekly) == 1:
        st.info("Only one week of data - this is your baseline.")
    last = weekly.iloc[-1]
    change = None if len(weekly) < 2 or weekly.iloc[-2]["volume"] == 0 else f"{(last['volume'] / weekly.iloc[-2]['volume'] - 1) * 100:+.1f}%"
    a, b = st.columns(2)
    a.metric("Workout volume last week", f"{last['volume']:,.0f}", change)
    b.metric("Days trained last week", int(last["days_trained"]))
    st.caption("Volume = sets x reps x weight_kg (bodyweight: sets x reps; cardio: minutes). Weeks run Mon-Sun.")
    left, right = st.columns(2)
    with left:
        exercise = st.selectbox("Progress chart for", sorted(df["exercise"].unique()))
        st.line_chart(df[df["exercise"] == exercise].groupby("week")["volume"].sum())
    with right:
        st.write("Personal bests")
        st.dataframe(coach.personal_bests(df), hide_index=True)

# ---------------- tab 3: AI coach ----------------
with tab_ai:
    notes = st.text_input("Anything hurting? (optional, not sent to the AI)")
    if coach.mentions_pain(notes):
        st.warning("If something hurts, stop and consult a doctor or qualified professional. This app cannot give medical advice.")
    if st.button("Generate summary and plan", type="primary"):
        try:
            with st.spinner("Writing summary..."):
                st.write(coach.get_summary(df, weight_info))
        except RuntimeError as e:
            st.error(str(e))
        try:
            with st.spinner("Building plan..."):
                plan = coach.get_plan(df)
            st.write("Next week's plan")
            st.dataframe(pd.DataFrame(plan["rows"]), hide_index=True)
            st.caption(f"Plan volume {plan['volume']:,.0f} is within the limit of {plan['limit']:,.0f} (last week +10%). Tries: {plan['attempts']}.")
            st.json(plan["rows"], expanded=False)
        except (RuntimeError, ValueError) as e:
            st.error(f"{e} Please try again.")

st.caption("Not medical advice. If something hurts, consult a professional.")
