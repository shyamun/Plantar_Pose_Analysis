"""Read the arthritis model's report parameters from Spot Marching report PDFs - unit-aware (1.3).

This is the colleague's pipelineparameterextraction.py (the script that made the training table of the built-in
arthritis model), changed only where 1.3 needs it:

  * 1.3 prints average / maximum pressures in N/m² by default (Settings -> pressure unit). The original script
    reads the 4-quadrant table as g/cm² whatever its header says (an N/m² report would give values 98 x too
    big) and finds the "Average / Maximum pressure (kPa)" rows by their label (an N/m² report has none). Here the
    quadrant table's unit is read from its header and every value is converted to g/cm², and the pressure rows
    are read in kPa, N/m² or g/cm² and converted to kPa - so the output columns mean the same thing for old
    (g/cm² / kPa) and new (N/m²) reports.
  * The folders are command-line arguments instead of a path written into the script.

Everything else - the regular expressions, the matching of reports to session tables, the 64 output columns - is
the original. The app itself does not use this script: it computes the same 36 numbers from the session
(core/arthritis_features.py; tests/test_v13.py checks both against each other on printed reports).

    python -m pip install pypdf pandas
    python tools/report_parameter_extraction.py REPORT_FOLDER HEALTHY_SESSIONS.csv UNHEALTHY_SESSIONS.csv OUT_FOLDER
    python tools/report_parameter_extraction.py --pdf one_report.pdf          (print one report's values)
"""
import argparse
import glob
import os
import re

import pandas as pd

KPA_TO_GCM2 = 101.9716 / 10.0          # the app's factor: 1 kPa = 10.19716 g/cm² (core/pressure.py)
N_M2_PER_KPA = 1000.0                  # 1 kPa = 1000 N/m²

QUADRANT_COLUMNS = (
    "Static_Hindfoot_Left_Avg_Pr_gcm2", "Static_Hindfoot_Left_Max_Pr_gcm2",
    "Static_Hindfoot_Right_Avg_Pr_gcm2", "Static_Hindfoot_Right_Max_Pr_gcm2",
    "Static_Forefoot_Left_Avg_Pr_gcm2", "Static_Forefoot_Left_Max_Pr_gcm2",
    "Static_Forefoot_Right_Avg_Pr_gcm2", "Static_Forefoot_Right_Max_Pr_gcm2",
)


def to_win_long_path(path):
    r"""
    Prefixes absolute Windows paths with \\?\ to bypass the 260-character MAX_PATH limit.
    """
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_path
    return abs_path


def clean_id(val):
    """
    Normalizes participant names/folder names (lowercase, alphanumeric only)
    for reliable matching between PDF reports and session CSVs.
    """
    if pd.isna(val):
        return ""
    return re.sub(r"[^a-z0-9]", "", str(val).lower())


def unit_of(text):
    """'N/m2', 'kPa' or 'g/cm2' for a printed unit such as 'N/m²', 'kPa', 'g/cm²' (None if not a pressure unit)."""
    t = str(text).strip().lower().replace("²", "2").replace(" ", "")
    if t in ("n/m2", "pa"):
        return "N/m2"
    if t == "kpa":
        return "kPa"
    if t == "g/cm2":
        return "g/cm2"
    return None


def to_gcm2(value, unit):
    if value is None:
        return None
    if unit == "N/m2":
        return round(value / N_M2_PER_KPA * KPA_TO_GCM2, 2)
    if unit == "kPa":
        return round(value * KPA_TO_GCM2, 2)
    return value


def to_kpa(value, unit):
    if value is None:
        return None
    if unit == "N/m2":
        return round(value / N_M2_PER_KPA, 2)
    if unit == "g/cm2":
        return round(value / KPA_TO_GCM2, 2)
    return value


def quadrant_unit(full_text):
    """The unit printed in the header of the 4-quadrant table ("Avg Pr (g/cm²)"); g/cm² if it can't be read."""
    start = full_text.find("Pressure Distribution")
    head = full_text[start:start + 400] if start >= 0 else full_text
    m = re.search(r"Avg\s*Pr\s*\(([^)]+)\)", head, re.IGNORECASE)
    return (unit_of(m.group(1)) if m else None) or "g/cm2"


def extract_cleaned_parameters_from_pdf(pdf_path):
    """
    Extracts the exact 9 report metadata fields and 36 cleaned biomechanical
    parameters matching 'healthy_persons_extracted_parameters_cleaned.csv'.
    1.3: quadrant pressures always in g/cm², average / maximum pressures always in kPa, whatever unit the
    report was printed in; Report_Pressure_Unit says which one that was.
    """
    from pypdf import PdfReader

    reader = PdfReader(to_win_long_path(pdf_path))
    full_text = "\n".join([page.extract_text() or "" for page in reader.pages])

    rec = {
        "Report_File_Name": os.path.basename(pdf_path),
        "Report_File_Path": pdf_path,
        "Report_Name": None,
        "Report_Age": None,
        "Report_Gender": None,
        "Report_Height_cm": None,
        "Report_Weight_kg": None,
        "Report_BMI": None,
        "Report_Foot_Condition": None,
    }

    # --- 1. Report Demographics (Section 1) ---
    m_name = re.search(r"Name:\s*([^\n\r|]+)", full_text)
    if m_name:
        rec["Report_Name"] = m_name.group(1).strip()

    m_ag = re.search(r"Age\s*/?\s*Gender:\s*(\d+)\s*/\s*([A-Za-z]+)", full_text, re.IGNORECASE)
    if m_ag:
        rec["Report_Age"] = int(m_ag.group(1))
        rec["Report_Gender"] = m_ag.group(2).strip()

    m_h = re.search(r"Height:\s*(\d+(?:\.\d+)?)\s*cm", full_text, re.IGNORECASE)
    if m_h:
        rec["Report_Height_cm"] = float(m_h.group(1))

    m_w = re.search(r"Weight:\s*(\d+(?:\.\d+)?)\s*kg", full_text, re.IGNORECASE)
    if m_w:
        rec["Report_Weight_kg"] = float(m_w.group(1))

    m_bmi = re.search(r"BMI:\s*(\d+(?:\.\d+)?)", full_text, re.IGNORECASE)
    if m_bmi:
        rec["Report_BMI"] = float(m_bmi.group(1))

    m_cond = re.search(r"Foot\s*/?\s*Joint\s*Condition:\s*([^\n\r|]+)", full_text, re.IGNORECASE)
    if m_cond:
        rec["Report_Foot_Condition"] = m_cond.group(1).strip()

    # --- 2. Static Hindfoot & Forefoot Pressures (g/cm²; 1.3: converted from the table's own unit) ---
    q_unit = quadrant_unit(full_text)
    rec["Report_Pressure_Unit"] = q_unit
    m_quad = re.search(
        r"Static\s*\([^\)]*\)?[\s\n]*Hind\s*foot[\s\n]*([\d.]+)[\s\n]+([\d.]+)[\s\n]+([\d.]+)[\s\n]+([\d.]+)[\s\n]*Forefoot[\s\n]*([\d.]+)[\s\n]+([\d.]+)[\s\n]+([\d.]+)[\s\n]+([\d.]+)",
        full_text,
        re.IGNORECASE,
    )
    if m_quad:
        for i, name in enumerate(QUADRANT_COLUMNS, start=1):
            rec[name] = to_gcm2(float(m_quad.group(i)), q_unit)

    # --- 3. Bilateral, Anterior, and Posterior Weight Distribution (%) ---
    m_bwd = re.search(
        r"Bilateral\s*Weight\s*Distribution[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%[\s\n\-]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%",
        full_text,
        re.IGNORECASE,
    )
    if m_bwd:
        rec["Bilateral_Weight_Dist_EO_Left_%"] = float(m_bwd.group(1))
        rec["Bilateral_Weight_Dist_EO_Right_%"] = float(m_bwd.group(2))
        rec["Bilateral_Weight_Dist_EC_Left_%"] = float(m_bwd.group(3))
        rec["Bilateral_Weight_Dist_EC_Right_%"] = float(m_bwd.group(4))
        rec["Bilateral_Weight_Asymmetry_EO_%"] = round(abs(float(m_bwd.group(1)) - float(m_bwd.group(2))), 2)

    m_ant = re.search(
        r"Anterior\s*Weight\s*Distribution[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%",
        full_text,
        re.IGNORECASE,
    )
    if m_ant:
        rec["Anterior_Weight_Dist_EO_Left_%"] = float(m_ant.group(1))
        rec["Anterior_Weight_Dist_EO_Right_%"] = float(m_ant.group(2))
        rec["Anterior_Weight_Dist_EO_Both_%"] = float(m_ant.group(3))
        rec["Anterior_Weight_Dist_EC_Left_%"] = float(m_ant.group(4))
        rec["Anterior_Weight_Dist_EC_Right_%"] = float(m_ant.group(5))
        rec["Anterior_Weight_Dist_EC_Both_%"] = float(m_ant.group(6))

    m_post = re.search(
        r"Posterior\s*Weight\s*Distribution[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%[\s\n]+([\d.]+)\s*%",
        full_text,
        re.IGNORECASE,
    )
    if m_post:
        rec["Posterior_Weight_Dist_EO_Left_%"] = float(m_post.group(1))
        rec["Posterior_Weight_Dist_EO_Right_%"] = float(m_post.group(2))
        rec["Posterior_Weight_Dist_EO_Both_%"] = float(m_post.group(3))
        rec["Posterior_Weight_Dist_EC_Left_%"] = float(m_post.group(4))
        rec["Posterior_Weight_Dist_EC_Right_%"] = float(m_post.group(5))
        rec["Posterior_Weight_Dist_EC_Both_%"] = float(m_post.group(6))

    # --- 4. Total Force (N) & Pressure (kPa; 1.3: from the kPa, N/m² or g/cm² row) ---
    def ext_triplet(label):
        m = re.search(label + r"[\s\n|:]*([\d.]+)[\s\n|]+([\d.]+)[\s\n|]+([\d.]+)", full_text, re.IGNORECASE)
        return (float(m.group(1)), float(m.group(2)), float(m.group(3))) if m else (None, None, None)

    def pressure_triplet(stat):
        for label, unit in ((r"\(kPa\)", "kPa"), (r"\(N/m(?:²|2)\)", "N/m2"), (r"\(g/cm(?:²|2)\)", "g/cm2")):
            vals = ext_triplet(stat + r"\s*pressure\s*" + label)
            if vals[0] is not None:
                return tuple(to_kpa(v, unit) for v in vals)
        return (None, None, None)

    rec["Total_Force_Left_N"], rec["Total_Force_Right_N"], rec["Total_Force_Both_N"] = ext_triplet(
        r"Total\s*force\s*\(N\)"
    )
    rec["Avg_Pressure_Left_kPa"], rec["Avg_Pressure_Right_kPa"], rec["Static_Avg_Pressure_Both_kPa"] = \
        pressure_triplet("Average")
    rec["Max_Pressure_Left_kPa"], rec["Max_Pressure_Right_kPa"], rec["Static_Max_Pressure_Both_kPa"] = \
        pressure_triplet("Maximum")

    # --- 5. Sway Ellipse Area (mm²) ---
    m_el = re.search(r"Area,\s*95\s*%\s*ellipse[^\d]*([\d.]+)[\s\n]+([\d.]+)", full_text, re.IGNORECASE)
    if m_el:
        rec["Sway_Ellipse_Area_EO_mm2"] = float(m_el.group(1))
        rec["Sway_Ellipse_Area_EC_mm2"] = float(m_el.group(2))

    return rec


def process_pipeline_reports(reports_dir, healthy_session_csv, unhealthy_session_csv, output_dir):
    """
    1. Loads 'our_pipeline_healthy_session_info.csv' and 'our_pipeline_unhealthy_session_info.csv'
       (keeping only the 18 clean session columns).
    2. Scans 'reports_dir' recursively for all PDF reports.
    3. Extracts the 36 cleaned biomechanical parameters + 9 report metadata fields.
    4. Matches each report to Healthy or Unhealthy and outputs two clean 64-column CSVs.
    """
    base_session_cols = [
        "Person_Folder_Name", "Health_Status", "Folder_Gender", "Folder_Age_Bracket",
        "Folder_BMI_Category", "Folder_Condition_Category", "Normalized_Height_cm",
        "Calculated_BMI", "Name", "Weight_kg", "Height_cm", "Session_Timestamp",
        "Age", "Gender", "Shoe_Size", "Test_Type", "ADC_Threshold", "Folder_Path",
    ]

    df_h_sess = pd.read_csv(healthy_session_csv)
    df_u_sess = pd.read_csv(unhealthy_session_csv)

    # Keep only the clean 18 session info columns (strips trailing prediction columns in unhealthy CSV)
    df_h_sess = df_h_sess[[c for c in base_session_cols if c in df_h_sess.columns]].copy()
    df_u_sess = df_u_sess[[c for c in base_session_cols if c in df_u_sess.columns]].copy()

    healthy_map = {}
    for _, row in df_h_sess.iterrows():
        for col in ["Person_Folder_Name", "Name"]:
            key = clean_id(row.get(col))
            if key:
                healthy_map[key] = row.to_dict()

    unhealthy_map = {}
    for _, row in df_u_sess.iterrows():
        for col in ["Person_Folder_Name", "Name"]:
            key = clean_id(row.get(col))
            if key:
                unhealthy_map[key] = row.to_dict()

    pdf_files = glob.glob(os.path.join(reports_dir, "**", "*.pdf"), recursive=True)
    if not pdf_files:
        print(f"[ERROR] No PDF files found inside '{reports_dir}'.")
        return

    print(f"Found {len(pdf_files)} PDF reports in '{reports_dir}'. Extracting cleaned parameters...\n")

    healthy_rows = []
    unhealthy_rows = []
    unmatched_reports = []
    matched_healthy_keys = set()
    matched_unhealthy_keys = set()

    for pdf_path in sorted(pdf_files):
        try:
            metrics = extract_cleaned_parameters_from_pdf(pdf_path)

            # Generate candidate match keys from Report_Name, PDF filename prefix, and parent folder names
            report_name_key = clean_id(metrics.get("Report_Name"))
            file_stem = os.path.splitext(os.path.basename(pdf_path))[0]
            file_prefix_key = clean_id(re.split(r"_\d{2}-\d{2}-\d{4}", file_stem)[0])
            parent_folder_key = clean_id(os.path.basename(os.path.dirname(pdf_path)))
            grandparent_folder_key = clean_id(os.path.basename(os.path.dirname(os.path.dirname(pdf_path))))

            candidate_keys = [
                k for k in [report_name_key, file_prefix_key, parent_folder_key, grandparent_folder_key] if k
            ]

            matched_group = None
            session_info = {}

            for k in candidate_keys:
                if k in healthy_map:
                    matched_group = "Healthy"
                    session_info = healthy_map[k]
                    matched_healthy_keys.add(clean_id(session_info.get("Person_Folder_Name")))
                    break
                elif k in unhealthy_map:
                    matched_group = "Unhealthy"
                    session_info = unhealthy_map[k]
                    matched_unhealthy_keys.add(clean_id(session_info.get("Person_Folder_Name")))
                    break

            if matched_group is None:
                unmatched_reports.append(os.path.basename(pdf_path))
                print(f"  [UNMATCHED] {os.path.basename(pdf_path)} (Report_Name: {metrics.get('Report_Name')})")
                continue

            combined_row = dict(session_info)
            combined_row["Foot_Joint_Condition"] = metrics.get("Report_Foot_Condition")
            combined_row.update(metrics)

            if matched_group == "Healthy":
                healthy_rows.append(combined_row)
            else:
                unhealthy_rows.append(combined_row)

            print(f"  [{matched_group:9s}] {session_info.get('Person_Folder_Name')} <- {os.path.basename(pdf_path)}"
                  f"  ({metrics.get('Report_Pressure_Unit')})")

        except Exception as e:
            print(f"  [ERROR    ] Failed on '{os.path.basename(pdf_path)}': {e}")

    # Enforce exact 64-column order matching healthy_persons_extracted_parameters_cleaned.csv
    exact_64_cols = [
        "Person_Folder_Name", "Health_Status", "Folder_Gender", "Folder_Age_Bracket",
        "Folder_BMI_Category", "Folder_Condition_Category", "Normalized_Height_cm",
        "Calculated_BMI", "Name", "Weight_kg", "Height_cm", "Session_Timestamp",
        "Age", "Gender", "Shoe_Size", "Test_Type", "ADC_Threshold", "Folder_Path",
        "Foot_Joint_Condition", "Report_File_Name", "Report_File_Path", "Report_Name",
        "Report_Age", "Report_Gender", "Report_Height_cm", "Report_Weight_kg",
        "Report_BMI", "Report_Foot_Condition",
        "Static_Hindfoot_Left_Avg_Pr_gcm2", "Static_Hindfoot_Left_Max_Pr_gcm2",
        "Static_Hindfoot_Right_Avg_Pr_gcm2", "Static_Hindfoot_Right_Max_Pr_gcm2",
        "Static_Forefoot_Left_Avg_Pr_gcm2", "Static_Forefoot_Left_Max_Pr_gcm2",
        "Static_Forefoot_Right_Avg_Pr_gcm2", "Static_Forefoot_Right_Max_Pr_gcm2",
        "Bilateral_Weight_Dist_EO_Left_%", "Bilateral_Weight_Dist_EO_Right_%",
        "Bilateral_Weight_Dist_EC_Left_%", "Bilateral_Weight_Dist_EC_Right_%",
        "Bilateral_Weight_Asymmetry_EO_%",
        "Anterior_Weight_Dist_EO_Left_%", "Anterior_Weight_Dist_EO_Right_%", "Anterior_Weight_Dist_EO_Both_%",
        "Anterior_Weight_Dist_EC_Left_%", "Anterior_Weight_Dist_EC_Right_%", "Anterior_Weight_Dist_EC_Both_%",
        "Posterior_Weight_Dist_EO_Left_%", "Posterior_Weight_Dist_EO_Right_%", "Posterior_Weight_Dist_EO_Both_%",
        "Posterior_Weight_Dist_EC_Left_%", "Posterior_Weight_Dist_EC_Right_%", "Posterior_Weight_Dist_EC_Both_%",
        "Total_Force_Left_N", "Total_Force_Right_N", "Total_Force_Both_N",
        "Avg_Pressure_Left_kPa", "Avg_Pressure_Right_kPa", "Static_Avg_Pressure_Both_kPa",
        "Max_Pressure_Left_kPa", "Max_Pressure_Right_kPa", "Static_Max_Pressure_Both_kPa",
        "Sway_Ellipse_Area_EO_mm2", "Sway_Ellipse_Area_EC_mm2",
    ]

    df_healthy_out = pd.DataFrame(healthy_rows).reindex(columns=exact_64_cols)
    df_unhealthy_out = pd.DataFrame(unhealthy_rows).reindex(columns=exact_64_cols)

    os.makedirs(output_dir, exist_ok=True)
    healthy_out_path = os.path.join(output_dir, "Healthy_extracted_parameters_cleaned.csv")
    unhealthy_out_path = os.path.join(output_dir, "Unhealthy_extracted_parameters_cleaned.csv")

    df_healthy_out.to_csv(healthy_out_path, index=False, encoding="utf-8-sig")
    df_unhealthy_out.to_csv(unhealthy_out_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 75)
    print("EXTRACTION COMPLETE")
    print("=" * 75)
    print(f"  Healthy Extracted CSV   ({len(df_healthy_out):2d} reports, {len(df_healthy_out.columns)} cols) -> {healthy_out_path}")
    print(f"  Unhealthy Extracted CSV ({len(df_unhealthy_out):2d} reports, {len(df_unhealthy_out.columns)} cols) -> {unhealthy_out_path}")
    if unmatched_reports:
        print(f"  Unmatched PDFs          ({len(unmatched_reports)} files): {unmatched_reports}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Report parameters of Spot Marching report PDFs (any pressure unit).")
    ap.add_argument("reports_dir", nargs="?", help="folder searched for *.pdf (sub-folders too)")
    ap.add_argument("healthy_csv", nargs="?", help="our_pipeline_healthy_session_info.csv")
    ap.add_argument("unhealthy_csv", nargs="?", help="our_pipeline_unhealthy_session_info.csv")
    ap.add_argument("output_dir", nargs="?", help="where the two *_extracted_parameters_cleaned.csv go")
    ap.add_argument("--pdf", help="print the values of one report and stop")
    a = ap.parse_args(argv)
    if a.pdf:
        for key, value in extract_cleaned_parameters_from_pdf(a.pdf).items():
            print(f"{key:36s} {value}")
        return 0
    if not (a.reports_dir and a.healthy_csv and a.unhealthy_csv and a.output_dir):
        ap.error("give REPORT_FOLDER HEALTHY_CSV UNHEALTHY_CSV OUT_FOLDER, or --pdf FILE")
    process_pipeline_reports(a.reports_dir, a.healthy_csv, a.unhealthy_csv, a.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
