"""Read a completed Joint17 test export and store clinician reviews separately."""

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3

import pandas as pd
import streamlit as st


VOLUME_NAMES = ("CT", "GT", "Joint17_Prediction")
DECISIONS = ("Acceptable", "Needs revision", "Unable to assess")


def volume_paths(root: Path, case_id: str) -> tuple[Path, ...]:
    return tuple(root / case_id / f"{case_id}_{name}.nii.gz" for name in VOLUME_NAMES)


@st.cache_data(max_entries=8, ttl=60)
def load_cohort(root: Path, stamps: tuple[int, ...]):
    """The file stamps invalidate cache entries when the export is replaced."""
    summary = json.loads((root / "summary.json").read_text())
    if (not summary.get("complete") or summary.get("split") != "test"
            or summary.get("optimizer_updates") != 0):
        raise ValueError("Choose a completed Joint17 test export.")
    patients = pd.read_csv(root / "patients.csv", dtype={"original_ct_id": str})
    classes = pd.read_csv(root / "case_classes.csv", dtype={"original_ct_id": str})
    if (len(patients) != summary["patient_count"]
            or not patients["original_ct_id"].str.fullmatch(r"[0-9]+", na=False).all()
            or patients["original_ct_id"].duplicated().any()
            or classes.duplicated(["original_ct_id", "label"]).any()
            or not classes["label"].isin(range(1, 18)).all()
            or set(classes["original_ct_id"]) != set(patients["original_ct_id"])):
        raise ValueError("The patient or structure table is inconsistent with the test summary.")
    grouped = classes.groupby("original_ct_id")
    counts = grouped.size()
    predicted = classes["predicted_voxels"].gt(0).groupby(classes["original_ct_id"]).sum()
    if (not patients["original_ct_id"].map(counts).eq(patients["gt_structures"]).all()
            or not patients["original_ct_id"].map(predicted).eq(patients["predicted_structures"]).all()
            or int(counts.sum()) != summary["gt_pairs"]
            or int(predicted.sum()) != summary["predicted_pairs"]):
        raise ValueError("Counts in the test summary and patient tables do not agree.")
    return summary, patients, classes


def connect_reviews(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.execute("""CREATE TABLE IF NOT EXISTS reviews (
        checkpoint TEXT NOT NULL, reviewer TEXT NOT NULL, case_id TEXT NOT NULL,
        target INTEGER NOT NULL, decision TEXT NOT NULL, note TEXT NOT NULL,
        reviewed_at TEXT NOT NULL,
        PRIMARY KEY (checkpoint, reviewer, case_id, target)
    )""")
    return connection


def get_reviews(path: Path, checkpoint: str, reviewer: str) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=["case_id", "target", "decision", "note", "reviewed_at"])
    with closing(connect_reviews(path)) as connection:
        return pd.read_sql_query(
            """SELECT case_id, target, decision, note, reviewed_at FROM reviews
            WHERE checkpoint=? AND reviewer=? ORDER BY case_id, target""",
            connection, params=(checkpoint, reviewer),
        )


def save_review(path: Path, checkpoint: str, reviewer: str, case_id: str,
                target: int, decision: str, note: str) -> None:
    if decision not in DECISIONS or not reviewer.strip() or target not in range(18):
        raise ValueError("A reviewer and a valid decision are required.")
    with closing(connect_reviews(path)) as connection, connection:
        connection.execute("""
          INSERT INTO reviews VALUES (?, ?, ?, ?, ?, ?, ?)
          ON CONFLICT (checkpoint, reviewer, case_id, target) DO UPDATE SET
            decision=excluded.decision, note=excluded.note, reviewed_at=excluded.reviewed_at
        """, (checkpoint, reviewer.strip(), case_id, target, decision, note.strip(),
              datetime.now(timezone.utc).isoformat(timespec="seconds")))
