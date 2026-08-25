"""
generate_datasets.py
====================
Generates three realistic synthetic CSVs that mimic Indian public-sector dataset schemas:
  - sample_census.csv       (~500 rows, 5 injected anomalies)
  - sample_mgnrega.csv      (~600 rows, 6 injected anomalies, 2 duplicate job_card_ids)
  - sample_election.csv     (~400 rows, 5 injected anomalies)

All anomalies are reproducible (random_state=42) and documented in anomaly_manifest.md.
Every injected row has is_anomaly=1; normal rows have is_anomaly=0.

Run:
    python datasets/generate_datasets.py
"""

import os
import random
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
random.seed(42)
np.random.seed(42)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

STATES = [
    "Maharashtra", "Karnataka", "Rajasthan", "Uttar Pradesh", "Madhya Pradesh",
    "Gujarat", "Bihar", "West Bengal", "Tamil Nadu", "Andhra Pradesh",
]

DISTRICTS_PER_STATE = {
    "Maharashtra": ["Pune", "Nashik", "Aurangabad", "Kolhapur", "Nagpur"],
    "Karnataka": ["Bengaluru", "Mysuru", "Hubballi", "Belagavi", "Mangaluru"],
    "Rajasthan": ["Jaipur", "Jodhpur", "Udaipur", "Kota", "Ajmer"],
    "Uttar Pradesh": ["Lucknow", "Kanpur", "Varanasi", "Agra", "Meerut"],
    "Madhya Pradesh": ["Bhopal", "Indore", "Gwalior", "Jabalpur", "Ujjain"],
    "Gujarat": ["Ahmedabad", "Surat", "Vadodara", "Rajkot", "Bhavnagar"],
    "Bihar": ["Patna", "Gaya", "Muzaffarpur", "Bhagalpur", "Darbhanga"],
    "West Bengal": ["Kolkata", "Howrah", "Siliguri", "Asansol", "Durgapur"],
    "Tamil Nadu": ["Chennai", "Coimbatore", "Madurai", "Tiruchirappalli", "Salem"],
    "Andhra Pradesh": ["Visakhapatnam", "Vijayawada", "Guntur", "Nellore", "Kurnool"],
}

PARTIES = ["INC", "BJP", "BSP", "SP", "TDP", "DMK", "AITC", "CPI", "NCP", "JDU"]


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


# ---------------------------------------------------------------------------
# 1. Census Dataset
# ---------------------------------------------------------------------------

def generate_census():
    rows = []
    district_id = 1

    for state in STATES:
        for district in DISTRICTS_PER_STATE[state]:
            for year in [2011, 2021]:
                base_pop = int(RNG.integers(200_000, 5_000_000))
                male_frac = RNG.uniform(0.50, 0.53)
                male_pop = int(base_pop * male_frac)
                female_pop = base_pop - male_pop
                literacy = round(RNG.uniform(55.0, 92.0), 2)
                sex_ratio = round((female_pop / male_pop) * 1000, 1)
                urban_frac = RNG.uniform(0.20, 0.70)
                urban_pop = int(base_pop * urban_frac)
                rural_pop = base_pop - urban_pop
                household_count = int(base_pop / RNG.uniform(4.0, 5.5))

                rows.append({
                    "district_id": f"D{district_id:04d}",
                    "district": district,
                    "state": state,
                    "year": year,
                    "total_population": base_pop,
                    "male_population": male_pop,
                    "female_population": female_pop,
                    "literacy_rate": literacy,
                    "sex_ratio": sex_ratio,
                    "household_count": household_count,
                    "urban_population": urban_pop,
                    "rural_population": rural_pop,
                    "is_anomaly": 0,
                })
            district_id += 1

    df = pd.DataFrame(rows)

    # ── Inject 5 anomalies ──────────────────────────────────────────────────

    # Anomaly A1: sex_ratio > 1500 (biologically implausible)
    idx = 10
    df.loc[idx, "sex_ratio"] = 1847.0
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly A2: literacy_rate > 100
    idx = 25
    df.loc[idx, "literacy_rate"] = 112.5
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly A3: urban + rural != total_population (consistency break)
    idx = 40
    df.loc[idx, "urban_population"] = df.loc[idx, "total_population"] + 500_000
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly A4: sudden population drop >60% between 2011 and 2021 for same district
    # Find a district that appears in both years — take district_id D0003
    mask = df["district_id"] == "D0003"
    years_idx = df[mask].index.tolist()
    if len(years_idx) >= 2:
        pop_2011 = df.loc[years_idx[0], "total_population"]
        df.loc[years_idx[1], "total_population"] = int(pop_2011 * 0.25)
        df.loc[years_idx[1], "is_anomaly"] = 1

    # Anomaly A5: negative rural_population
    idx = 60
    df.loc[idx, "rural_population"] = -45_000
    df.loc[idx, "is_anomaly"] = 1

    df = df.reset_index(drop=True)
    out_path = os.path.join(OUT_DIR, "sample_census.csv")
    df.to_csv(out_path, index=False)
    print(f"[census]   Wrote {len(df)} rows → {out_path}")
    print(f"           Injected anomalies: {df['is_anomaly'].sum()} rows")
    return df


# ---------------------------------------------------------------------------
# 2. MGNREGA Dataset
# ---------------------------------------------------------------------------

MGNREGA_SCHEMES = ["PMAY", "MGNREGS-A", "MGNREGS-B", "IAY", "NSAP"]

FIRST_NAMES = [
    "Ramesh", "Suresh", "Geeta", "Sita", "Amit", "Priya", "Ravi",
    "Sunita", "Mohan", "Lakshmi", "Arun", "Meena", "Vijay", "Kavita",
]
LAST_NAMES = [
    "Sharma", "Patel", "Yadav", "Singh", "Gupta", "Verma", "Mishra",
    "Tiwari", "Joshi", "Desai", "Nair", "Reddy", "Iyer", "Pillai",
]


def rand_name():
    return f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"


def generate_mgnrega():
    rows = []
    jc_counter = 1

    for state in STATES:
        for district in DISTRICTS_PER_STATE[state][:3]:  # 3 districts per state
            district_wage = round(RNG.uniform(200, 350), 2)
            for month_offset in range(4):  # 4 months
                year = 2023
                month = 1 + month_offset
                n_workers = int(RNG.integers(8, 18))
                for _ in range(n_workers):
                    jc_id = f"JC{jc_counter:06d}"
                    jc_counter += 1
                    days = int(RNG.integers(5, 26))
                    wage = round(district_wage * RNG.uniform(0.9, 1.1), 2)
                    total_wage = round(days * wage, 2)
                    attendance = round(days / 26, 3)

                    rows.append({
                        "job_card_id": jc_id,
                        "district": district,
                        "state": state,
                        "year": year,
                        "month": month,
                        "beneficiary_name": rand_name(),
                        "days_worked": days,
                        "wage_per_day": wage,
                        "total_wage": total_wage,
                        "attendance_ratio": attendance,
                        "scheme_code": random.choice(MGNREGA_SCHEMES),
                        "is_anomaly": 0,
                    })

    df = pd.DataFrame(rows)

    # ── Inject 6 anomalies ──────────────────────────────────────────────────

    # Anomaly B1: days_worked > 31 (impossible for a single month)
    idx = 15
    df.loc[idx, "days_worked"] = 45
    df.loc[idx, "total_wage"] = df.loc[idx, "wage_per_day"] * 45
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly B2: wage_per_day is 6× district average
    idx = 30
    df.loc[idx, "wage_per_day"] = 1850.0
    df.loc[idx, "total_wage"] = 1850.0 * df.loc[idx, "days_worked"]
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly B3: attendance_ratio > 1.0
    idx = 55
    df.loc[idx, "attendance_ratio"] = 1.45
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly B4: total_wage inconsistency (total_wage ≠ days_worked × wage_per_day)
    idx = 80
    df.loc[idx, "total_wage"] = df.loc[idx, "total_wage"] * 3.5  # inflated
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly B5 & B6: Duplicate job_card_id with conflicting beneficiary_name (fusion test)
    # Copy row 100 to a new row but change the name
    dup_row = df.loc[100].copy()
    dup_jc_id = df.loc[100, "job_card_id"]
    dup_row["beneficiary_name"] = "Conflict Name Duplicate"
    dup_row["is_anomaly"] = 1
    df.loc[100, "is_anomaly"] = 1  # original also marked for fusion test

    # Append duplicate row
    dup_df = pd.DataFrame([dup_row])
    df = pd.concat([df, dup_df], ignore_index=True)

    # Anomaly B6: negative total_wage
    idx = 120
    df.loc[idx, "total_wage"] = -4500.0
    df.loc[idx, "is_anomaly"] = 1

    df = df.reset_index(drop=True)
    out_path = os.path.join(OUT_DIR, "sample_mgnrega.csv")
    df.to_csv(out_path, index=False)
    print(f"[mgnrega]  Wrote {len(df)} rows → {out_path}")
    print(f"           Injected anomalies: {df['is_anomaly'].sum()} rows")
    return df, dup_jc_id


# ---------------------------------------------------------------------------
# 3. Election Dataset
# ---------------------------------------------------------------------------

def generate_election():
    rows = []
    const_id = 1

    for state in STATES:
        n_constituencies = 20
        for c in range(n_constituencies):
            const_name = f"{state[:3].upper()}-{c+1:02d}"
            for year in [2019, 2024]:
                registered = int(RNG.integers(80_000, 500_000))
                booths = int(registered / RNG.uniform(800, 1200))
                turnout_pct = round(RNG.uniform(0.45, 0.80), 4)
                votes_polled = int(registered * turnout_pct)

                # Split votes across 3–5 candidates
                n_candidates = int(RNG.integers(3, 6))
                splits = RNG.dirichlet(np.ones(n_candidates))

                for i, split in enumerate(splits):
                    party = PARTIES[i % len(PARTIES)]
                    candidate_votes = int(votes_polled * split)
                    rows.append({
                        "constituency_id": f"C{const_id:05d}",
                        "constituency_name": const_name,
                        "state": state,
                        "election_year": year,
                        "candidate_name": f"Candidate_{const_id}_{i+1}",
                        "party": party,
                        "votes_polled": candidate_votes,
                        "total_registered_voters": registered,
                        "voter_turnout_pct": round(turnout_pct * 100, 2),
                        "booth_count": booths,
                        "is_anomaly": 0,
                    })
            const_id += 1

    df = pd.DataFrame(rows)

    # ── Inject 5 anomalies ──────────────────────────────────────────────────

    # Anomaly C1: votes_polled > total_registered_voters (impossible)
    idx = 5
    df.loc[idx, "votes_polled"] = df.loc[idx, "total_registered_voters"] + 50_000
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly C2: voter_turnout_pct inconsistent with votes_polled/total_registered
    # (turnout says 95% but votes/registered = ~40%)
    idx = 20
    df.loc[idx, "voter_turnout_pct"] = 95.0
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly C3: booth_count = 0 with non-zero votes_polled
    idx = 50
    df.loc[idx, "booth_count"] = 0
    df.loc[idx, "votes_polled"] = 12_500
    df.loc[idx, "is_anomaly"] = 1

    # Anomaly C4: Sudden vote spike in one constituency between years (hysteresis test)
    # Find a constituency_id that appears in both years
    cids = df["constituency_id"].value_counts()
    spike_cid = cids.index[0]
    mask = (df["constituency_id"] == spike_cid) & (df["election_year"] == 2024)
    spike_idx = df[mask].index[0]
    df.loc[spike_idx, "votes_polled"] = df.loc[spike_idx, "total_registered_voters"] * 3
    df.loc[spike_idx, "is_anomaly"] = 1

    # Anomaly C5: voter_turnout_pct > 100
    idx = 100
    df.loc[idx, "voter_turnout_pct"] = 143.7
    df.loc[idx, "is_anomaly"] = 1

    df = df.reset_index(drop=True)
    out_path = os.path.join(OUT_DIR, "sample_election.csv")
    df.to_csv(out_path, index=False)
    print(f"[election] Wrote {len(df)} rows → {out_path}")
    print(f"           Injected anomalies: {df['is_anomaly'].sum()} rows")
    return df


# ---------------------------------------------------------------------------
# 4. Anomaly Manifest
# ---------------------------------------------------------------------------

MANIFEST = """# Anomaly Manifest — Injected Anomalies in Sample Datasets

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
"""


def write_manifest():
    out_path = os.path.join(OUT_DIR, "anomaly_manifest.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(MANIFEST)
    print(f"[manifest] Wrote → {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Generating sample datasets...\n")
    generate_census()
    generate_mgnrega()
    generate_election()
    write_manifest()
    print("\nDone. All files written to:", OUT_DIR)
