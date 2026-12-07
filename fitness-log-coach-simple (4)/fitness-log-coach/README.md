# Fitness Log Progress Coach (AI-33)

Upload a workout log (CSV) and get a weekly progress summary, personal bests, charts per exercise and a
safe plan for next week. Built with Streamlit, pandas and the Groq API.

**Live app:** TODO (paste your Streamlit Community Cloud link)

## Features
- **Sample data opens automatically** (weight-loss or weight-gain sample); upload your own CSV in the sidebar to replace it. Everything updates automatically.
- **Weight forecast:** straight-line linear regression (least squares, numpy) on your weigh-ins predicts weight up to 12 weeks ahead, with an approximate 95% range.
- **Goal selection:** Weight Loss or Weight Gain. The app says whether your trend is on track, estimates when you reach a target weight, and labels the totals as gained or lost.
- **Interactive chart:** actual weights, fitted trend, prediction, range and target line (hover, drag, zoom).
- **Progress cards:** current weight, predicted weight, total gained/lost, weekly progress, plus a weekly table.
- Needs at least 6 weigh-ins over 14+ days to predict; otherwise a clear message is shown.

## Problem and dataset
People log workouts but cannot tell if they are improving or overdoing it. `data/workout_log.csv` is
**synthetic** (made by `generate_data.py`): 180 rows, 7 Sep - 5 Dec 2026, columns
`date, exercise, sets, reps, weight_kg, duration_min, effort` plus the **optional** `body_weight_kg` (body weight on days you weighed in; leave blank otherwise).
`workout_log_gain.csv` is the weight-gain sample. No real personal data.

## AI workflow and prompts
```
CSV -> check (pandas) -> numbers (pandas) -> Groq: summary -> Groq: plan JSON -> Python checks 10% rule -> show
```
- pandas does ALL numbers: weekly volume, personal bests, days trained, plan volume.
- The LLM only writes the summary text and suggests the plan as JSON `{day, exercise, sets, reps}`.
- Only small tables are sent (last 4 weeks of totals, and last week's sessions). Never the whole CSV.
- Prompts: `prompts/summary_prompt.txt`, `plan_prompt_v1.txt`, `plan_prompt_v2.txt`.
- Model: `llama-3.3-70b-versatile` on Groq (change with `GROQ_MODEL`; check Groq's model list if the call fails).

Volume = sets x reps x weight_kg (bodyweight: sets x reps; cardio: minutes). Weeks run Monday-Sunday.
Simplification: strength and cardio share one total, and the 10% limit applies to that total.

## Critical rule
`check_plan()` in `coach.py` adds up the plan's volume in Python and rejects anything above last week x 1.10.
A rejected plan is retried once; if it fails again the app shows a clear message.

## Test results
See `test-log.md` (30 offline tests pass; live Groq tests and the prompt experiment to be filled in).

## Improvement and re-test
One prompt change (plan prompt v1 -> v2). Results: TODO (copy from test-log.md).

## Responsible AI checks
- No medical, injury or supplement advice: stated in prompts, plus a word check on the summary.
- Pain words in the notes box show a "consult a professional" note (the notes are not sent to the AI).
- First-week data is a baseline: no invented improvement.
- API key only from `st.secrets` or `.env` (git-ignored). Synthetic data only.
- API errors, empty files, wrong columns and invalid AI output show clear messages.

## Run
```bash
pip install -r requirements.txt
cp .env.example .env        # add GROQ_API_KEY
streamlit run app.py        # tick "Use sample data"
python tests/test_coach.py
```
Deploy: push to GitHub, create the app on share.streamlit.io, add `GROQ_API_KEY` under App settings -> Secrets.
