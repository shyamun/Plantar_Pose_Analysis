"""
core/outputs.py  -  v38.3 Settings -> General -> Outputs

    write_patients_csv(base)   <data folder>/All_Patients_Details.csv: one row per session with the patient's details
                               (name, age, gender, height, weight, BMI, shoe size, foot / joint condition), the test,
                               its date / time and folder - every patient of the data folder, sorted by patient and date.

Data Collection updates it after every test when Settings -> General -> Outputs -> "Patients' details CSV" is on;
Settings has "Create it now". The file is written next to the subject folders (it is a file, so the session lists
never take it for a subject) and replaced in one step, so a half-written file is never left behind.
"""

import csv
import os

from core import sessions as S

PATIENTS_CSV = "All_Patients_Details.csv"
COLUMNS = ("Patient", "Name", "Age", "Gender", "Height_cm", "Weight_kg", "BMI", "Shoe_Size", "Foot_Joint_Condition",
           "Test", "Date", "Time", "Session_Folder")
TEST_NAMES = {"static": "Static", "postural": "Postural", "spot_marching": "Spot Marching", "dynamic": "Dynamic"}


def _number(value, digits=1):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return ""
    return f"{v:.{digits}f}".rstrip("0").rstrip(".") if v > 0 else ""


def patient_rows(base_directory):
    """[[column values]] of every session in the data folder, sorted by patient, then date / time."""
    rows = []
    for patient in S.scan_data_folder(base_directory) or []:
        for refs in patient.analyses.values():
            for ref in refs:
                info = S.read_session_info(ref.path) or {}
                when = ref.when or S.parse_timestamp(ref.timestamp)
                weight, height = info.get("weight_kg"), info.get("height_cm")
                try:
                    bmi = float(weight) / (float(height) / 100.0) ** 2
                except (TypeError, ValueError, ZeroDivisionError):
                    bmi = None
                rows.append((patient.name.casefold(), when.isoformat() if when else ref.timestamp, [
                    patient.name, info.get("name") or patient.name, info.get("age") or "", info.get("gender") or "",
                    _number(height), _number(weight), _number(bmi), info.get("shoe_size") or "",
                    info.get("foot_joint_condition") or "", TEST_NAMES.get(ref.kind, ref.kind),
                    when.strftime("%d-%m-%Y") if when else "", when.strftime("%H:%M") if when else "",
                    os.path.relpath(ref.path, base_directory)]))
    rows.sort(key=lambda r: (r[0], r[1]))
    return [r[2] for r in rows]


def write_patients_csv(base_directory, path=None):
    """Write All_Patients_Details.csv into the data folder. Returns (path, number of sessions)."""
    if not base_directory or not os.path.isdir(base_directory):
        raise FileNotFoundError(f"The data folder does not exist: {base_directory}")
    path = path or os.path.join(base_directory, PATIENTS_CSV)
    rows = patient_rows(base_directory)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:          # utf-8-sig: Excel shows names correctly
        writer = csv.writer(f)
        writer.writerow(COLUMNS)
        writer.writerows(rows)
    try:
        os.replace(tmp, path)
    except PermissionError:
        os.remove(tmp)
        raise PermissionError(f"{os.path.basename(path)} is open in another program (Excel?) - close it and try again.")
    return path, len(rows)
