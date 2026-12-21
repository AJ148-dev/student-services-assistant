# Data card: synthetic student records

| | |
|---|---|
| **What** | Synthetic student records in the fixed Annex C schema: `students`, `courses`, `attendance`, `results` (SQLite, loaded from `data/students/*.csv`) |
| **Real people?** | No. All names and records are LLM-generated and fictional. No real student data was used or seen. |
| **Generator** | `scripts/generate_students.py`, model **`qwen2.5:7b` via local Ollama**, temperature 0.8, seeds 42+attempt, 4 students per call |
| **Prompts (verbatim)** | `prompts/student_generation_system.txt`, `prompts/student_generation_user.txt`. Every message sent and every raw response is in `data/students/generation_log.jsonl`. |
| **Size** | 32 students · 2 programmes (B.Tech CSE, B.Tech ECE) · 2 batches (2024 sem 5, 2025 sem 3) · 6 courses · 96 attendance rows · 96 result rows |
| **Validation** | `scripts/validate_data.py` → `data/students/validation_report.txt`: **0 violations, 0 warnings** |

## How the data was produced
1. **Course catalogue fixed by us** (3 per programme, semester 3), so course codes are stable for questions like "my attendance in Data Structures".
2. **The LLM generates** names, CGPA and, per course, classes held/attended and internal/external marks, as JSON.
3. **Schema enforcement:** each response is parsed with Pydantic (ranges: internal 0–40, external 0–60, held 35–60,
   attended ≤ held, absent ⇒ external = 0, exactly one record per given course, exact student count).
   Invalid output is sent back to the model with the validation error (max 3 attempts).
   *Observed:* 9 calls, **1 rejected** (internal marks 41 > 40), fixed on retry.
4. **Derived fields are computed by code, never by the LLM:** `student_id` (S1001…), `total_marks = internal + external`,
   `result` (PASS if total ≥ pass mark from AR-2024 §6.2, else FAIL; ABSENT/DETAINED set explicitly),
   `active_backlogs = #results in {FAIL, ABSENT, DETAINED}`. These fields are consistent by construction.
5. **Edge cases injected deterministically** (an LLM cannot reliably hit exact boundaries), listed in `edge_cases.json`.
6. **Full validator** runs at the end. Generation fails if any violation remains.

## Edge cases (thresholds traced to clauses)
| Case | Student / course | Clause |
|---|---|---|
| Attendance exactly at threshold (40/50 = 80%) | S1009 / CS201 | ACAD-2026-08 §2 |
| One class below threshold (39/50 = 78%, within condonation) | S1010 / CS201 | ACAD-2026-08 §2, AR-2024 §7.3 |
| Exactly 75% (threshold before 1 Aug 2026; use `as_of_date`) | S1011 / CS202 | AR-2024 §7.1 |
| Failed with total = pass mark − 1 (39) | S1001 / CS201, S1017 / EC201 | AR-2024 §6.2 |
| Total exactly at pass mark (40) → PASS | S1027 / MA211 | AR-2024 §6.2 |
| Absent in end-semester exam | S1002 / MA201, S1003 / MA201 (injected); S1012 / CS201, S1028 / EC201 (LLM-generated) | AR-2024 §5.1, §9.1 |
| Detained (attendance 45.8%) | S1012 / CS202 | AR-2024 §7.2 |
| Zero classes attended (attended = 0), detained | S1025 / EC202 | AR-2024 §7.2 |
| 100% attendance (attended = held) | S1026 / all | – |
| Multiple backlogs (3) | S1003 | AR-2024 §10.1 |
| CGPA exactly at placement cut-off (6.50) / 0.01 below (6.49) | S1004 / S1005 | TPO-2025 §3.1 |
| What-if: one backlog, CGPA 6.80 → eligible after supplementary | S1001 | TPO-2025 §3.2–3.3 |
| Maximum marks 40 + 60 = 100 | S1018 / EC201 | AR-2024 §6.1 |

## Distributions
CGPA 5.40–8.96 (median 7.31) · attendance 0–100% (median 91.7%, 7 of 96 rows below 80%) ·
results PASS 86, FAIL 4, ABSENT 4, DETAINED 2 · active backlogs: 0 → 25 students, 1 → 5, 2 → 1, 3 → 1.

## Assumptions and limitations
* `results` columns beyond `student_id` are our reading of Annex C (page cut off in our copy): `course_code, internal_marks,
  external_marks, total_marks, result`. Marks split 40/60 per AR-2024 §6.1.
* One exam attempt per course (no history), and CGPA is not recomputed from marks. It is an LLM-generated plausible value.
* Names come from a 7B model asked for "fictional Indian names". They are common names and could coincide with real
  people, but are not linked to any real records.
* Small dataset (32 students), made for functional testing, not for statistics.
