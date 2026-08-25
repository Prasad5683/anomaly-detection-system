# Anomaly Manifest — Injected Anomalies in Sample Datasets

This file documents every deliberately injected anomaly across the three sample datasets.
Use this as ground truth when evaluating detection precision/recall in the demo and viva.

---

## sample_census.csv

| ID | Row (0-indexed) | Field | Injected Value | Why It's Anomalous |
|----|----------------|-------|----------------|--------------------|
| A1 | 10 | sex_ratio | 1847.0 | Sex ratio > 1500 females/1000 males is biologically implausible |
| A2 | 25 | literacy_rate | 112.5 | Literacy rate cannot exceed 100% |
| A3 | 40 | urban_population | total_pop + 500,000 | urban + rural ≠ total_population (consistency violation) |
| A4 | Row for D0003 year 2021 | total_population | ~25% of 2011 value | >60% population drop between Census years for same district |
| A5 | 60 | rural_population | -45,000 | Negative population is impossible |

---

## sample_mgnrega.csv

| ID | Row (0-indexed) | Field | Injected Value | Why It's Anomalous |
|----|----------------|-------|----------------|--------------------|
| B1 | 15 | days_worked | 45 | A single month has at most 31 days |
| B2 | 30 | wage_per_day | 1850.0 | ~6× the district average wage per day |
| B3 | 55 | attendance_ratio | 1.45 | Attendance ratio cannot exceed 1.0 |
| B4 | 80 | total_wage | ~3.5× actual | total_wage ≠ days_worked × wage_per_day |
| B5 | 100 + last row | job_card_id (duplicate) | Same JC ID, different beneficiary_name | Duplicate job card with conflicting name (fusion conflict test) |
| B6 | 120 | total_wage | -4500.0 | Negative wage disbursement is impossible |

---

## sample_election.csv

| ID | Row (0-indexed) | Field | Injected Value | Why It's Anomalous |
|----|----------------|-------|----------------|--------------------|
| C1 | 5 | votes_polled | registered_voters + 50,000 | Votes polled exceeds total registered voters |
| C2 | 20 | voter_turnout_pct | 95.0 | Inconsistent with actual votes_polled/registered ratio (~40%) |
| C3 | 50 | booth_count | 0 | Zero booths with 12,500 votes polled — logistically impossible |
| C4 | First 2024 row of top constituency | votes_polled | 3× registered voters | Sudden extreme spike vs prior year (hysteresis test case) |
| C5 | 100 | voter_turnout_pct | 143.7 | Turnout percentage > 100% is impossible |

---

## Detection Expectations

- **Isolation Forest** should flag: A1, A2, A5, B2, B4, B6, C1, C4, C5 (statistical outliers)
- **Z-Score** should flag: A1 (sex_ratio), A2 (literacy_rate), B1 (days_worked), B2 (wage_per_day), B3 (attendance_ratio), C1 (votes_polled), C5 (voter_turnout_pct)
- **Hysteresis** should flag: C4 (sudden vote spike between years), B2 (sustained wage spike across months)
- **Fusion conflict** should flag: B5 (duplicate job_card_id with different name)
- **Rule-based consistency** should flag: A3 (urban+rural≠total), B4 (total_wage≠days×wage), C2 (turnout inconsistency), C3 (zero booths + votes)
