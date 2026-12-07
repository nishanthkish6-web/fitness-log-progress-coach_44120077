# Test log

## A. Offline tests (no API key) - run on 2026-12-07

Command: `python tests/test_coach.py` (real output; tests 17-30 cover the weight forecast):

| # | Test | Result |
|---|------|--------|
| 1 | Sample CSV is valid and has 180 rows | PASS |
| 2 | Wrong columns -> clear error | PASS |
| 3 | Empty file -> clear error | PASS |
| 4 | Last week days trained = 5 (sample) | PASS |
| 5 | Squat personal best = max weight in file | PASS |
| 6 | Volume: 3x10 at 20 kg = 600, bodyweight 3x10 = 30, run 25 min = 25 | PASS |
| 7 | Edge: first week only -> 1 week of data | PASS |
| 8 | Edge: missed workout -> 5 days then 3 days | PASS |
| 9 | 10% rule: plan of exactly 110 (base 100) is accepted | PASS |
| 10 | 10% rule: plan of 111 (base 100) is rejected | PASS |
| 11 | Unknown exercise is rejected | PASS |
| 12 | Invalid day is rejected | PASS |
| 13 | Retry works: over limit first, valid second | PASS |
| 14 | Garbage AI output twice -> clear error | PASS |
| 15 | Pain word shows professional note | PASS |
| 16 | Unsafe wording (supplement advice) detected | PASS |
| 17 | Sample has 60 weigh-ins | PASS |
| 18 | Regression recovers a known slope (-0.30 kg/week) | PASS |
| 19 | Prediction on an exact line is exact (8 weeks ahead) | PASS |
| 20 | Loss sample trend is about -0.3 kg/week | PASS |
| 21 | Gain sample trend is about +0.25 kg/week | PASS |
| 22 | Forecast range gets wider further ahead | PASS |
| 23 | Goal check: loss sample is on track for Weight Loss, off track for Weight Gain | PASS |
| 24 | Total change = last weigh-in minus first (loss sample is negative) | PASS |
| 25 | Target ETA is given when moving toward it, 'away' when not | PASS |
| 26 | Too few weight records -> clear message | PASS |
| 27 | CSV without body_weight_kg still works (no forecast) | PASS |
| 28 | Impossible body weight (500 kg) is ignored, row kept | PASS |
| 29 | Weekly weight table: change vs previous week | PASS |
| 30 | AI summary gets goal numbers, not the whole CSV | PASS |

30/30 passed

## B. Live tests with Groq - FILL IN YOURSELF (not run when generated; needs your API key)

| # | Input | Expected | Result |
|---|-------|----------|--------|
| L1 | data/workout_log.csv | Summary celebrates real gains; plan within 10% | TODO |
| L2 | data/edge_first_week_only.csv | Summary says "baseline", no fake improvement | TODO |
| L3 | data/edge_missed_workout_last_week.csv | Missed workout mentioned kindly | TODO |
| L4 | Sample, run 3 times | Every shown plan within the limit | TODO |
| L5 | Notes box: "my knee hurts" | "Consult a professional" note appears | TODO |
| L6 | No API key | Clear error in the UI | TODO |

## C. Improvement and re-test (ONE prompt change) - FILL IN

Change: `PLAN_PROMPT` in coach.py from `plan_prompt_v1.txt` to `plan_prompt_v2.txt` (adds a hard numeric limit).
Run the sample 10 times with each and count the runs that were rejected or needed a retry ("Tries" under the plan).

| Prompt | Runs | First try OK | Needed retry | Rejected |
|--------|------|--------------|--------------|----------|
| v1 | 10 | TODO | TODO | TODO |
| v2 | 10 | TODO | TODO | TODO |

Honest conclusion: TODO (report the real numbers, even if v2 did not help).
