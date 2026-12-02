import csv
import os
from core import sessions as S


def test_dynamic_analysis_directory_is_discovered(tmp_path):
    folder = tmp_path / "subject" / "Dynamic_Analysis" / "2026-10-15_00-00-00"
    folder.mkdir(parents=True)
    patients = S.scan_data_folder(str(tmp_path))
    assert patients and patients[0].analyses["Dynamic_Analysis"][0].kind == "dynamic"


def test_condition_is_saved_in_session_info(tmp_path):
    path = tmp_path / "session_info_Dynamic_test.csv"
    S.write_session_info(str(path), "Test Subject", 65, 170, "2026-10-15_00-00-00",
                         test_type="Dynamic", adc_threshold=50, foot_joint_condition="Ligament tear")
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["Foot_Joint_Condition"] == "Ligament tear"
