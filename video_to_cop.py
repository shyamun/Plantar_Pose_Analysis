"""
Video -> Frames -> COP/MAX pipeline
=====================================

Extracts frames from a video at a chosen frames-per-second rate,
saves them as images to a folder, then runs the EXISTING
cop_pipeline_2.py (process_dataset) on that folder, unchanged.

REQUIREMENT: keep this file in the SAME FOLDER as cop_pipeline_2.py
(the file containing max_cop / build_pressure_map / process_image /
process_dataset - unchanged).

HOW TO USE
----------
As a standalone script:
    Edit the settings under "EDIT THESE" below, then run:
    python video_to_cop.py

Called from another script (e.g. Complete_code.py):
    import video_to_cop

    video_to_cop.run_pipeline_on_video(
        video_path=video_eyes_open,
        frames_output_dir=os.path.join(SAVE_DIR, "Frames_EyesOpen"),
        cop_output_root=os.path.join(SAVE_DIR, f"COP_EyesOpen_Sanjeevi_82.0kg"),
        max_output_root=os.path.join(SAVE_DIR, f"MAX_EyesOpen_Sanjeevi_82.0kg"),
        target_fps=2,
        image_ext=".png",
    )
"""

import os
import cv2
import numpy as np

from cop_pipeline_2 import process_dataset, thickness
from core import pressure as P


# ------------------------------------------------------------------
# EDIT THESE (only used when running this file directly, i.e. NOT
# when it's imported and run_pipeline_on_video() is called instead)
# ------------------------------------------------------------------
VIDEO_PATH = r"C:\Users\91935\website\research internship\Dept Data\Data_Output\Shyam_video\video_EyesClosed_Shyam_video_70.0kg_20260909_160959.mp4"

FRAMES_OUTPUT_DIR = r"research internship\gdrive_things\Extracted_Frames"

TARGET_FPS = 10  # how many frames per SECOND to extract from the video
                # (independent of the video's own native fps)

COP_OUTPUT_ROOT = (
    fr"research internship\gdrive_things\Conference of our data\Data_Images\Dataset_line_valid_cop{thickness}"
)

MAX_OUTPUT_ROOT = (
    fr"research internship\gdrive_things\Conference of our data\Data_Images\Dataset_line_valid_max{thickness}"
)

IMAGE_EXT = ".png"
# ------------------------------------------------------------------


def extract_frames(video_path, output_dir, target_fps, image_ext=".png"):
    """Extracts frames from video_path at target_fps and saves them as
    sequentially numbered images in output_dir.

    Uses an accumulator (not a simple modulo on frame index) so the
    sampling stays accurate even when the video's native fps doesn't
    divide evenly by target_fps.
    """
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Could not open video: {video_path}")

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 0:
        print("[Warning] Could not read source fps from video, assuming 30.")
        source_fps = 30.0

    total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if target_fps <= 0 or target_fps > source_fps:
        print(f"[Warning] target_fps={target_fps} invalid or exceeds source "
              f"fps={source_fps:.2f}; using source fps instead.")
        target_fps = source_fps

    frame_interval = source_fps / target_fps  # source frames per saved frame

    saved_count = 0
    next_frame_to_save = 0.0
    frame_idx = 0

    print(f"Source video: {video_path}")
    print(f"Source fps: {source_fps:.2f}  |  Total source frames: {total_source_frames}")
    print(f"Extracting at {target_fps} fps -> saving every {frame_interval:.2f} source frames")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx >= next_frame_to_save:
            out_path = os.path.join(output_dir, f"frame_{saved_count:05d}{image_ext}")
            cv2.imwrite(out_path, frame)
            saved_count += 1
            next_frame_to_save += frame_interval

        frame_idx += 1

    cap.release()
    print(f"Extracted {saved_count} frames -> {output_dir}\n")
    return saved_count


def run_pipeline_on_frames(
    frames_output_dir,
    cop_output_root,
    max_output_root,
    cg_csv_path,
    cg_image_path,
    quadrant_cop_output_root=None,
    weight_kg=None,
    image_ext=".png",
    on_stage=None,
):
    """COP / MAX (cop_pipeline_2, unchanged), CG CSV + plot, COP 4Q and the
    precomputed Static Info JSON for a folder of recorded frames.

    v26: the capture modules now write every recorded frame straight to
    frames_output_dir as a lossless PNG (the same image the video is made
    of), so this no longer has to decode them back out of the compressed
    .mp4 first.

    v38: on_stage(text) is told which of the two steps runs (Data Processing progress).
    """
    if on_stage:
        on_stage("COP / MAX / CG")
    process_dataset(
        input_root=frames_output_dir,
        cop_output_root=cop_output_root,
        max_output_root=max_output_root,
        image_path=cg_image_path,
        csv_path=cg_csv_path
    )

    if quadrant_cop_output_root and weight_kg is not None:
        if on_stage:
            on_stage("COP 4Q / Static Info")
        save_quadrant_cop_images(
            frames_output_dir, quadrant_cop_output_root, weight_kg, image_ext=image_ext
        )

    return {
        "frames_output_dir": frames_output_dir,
        "cop_output_root": cop_output_root,
        "max_output_root": max_output_root,
    }


def run_pipeline_on_video(
    video_path,
    frames_output_dir,
    cop_output_root,
    max_output_root,
    
    cg_csv_path,
    cg_image_path,
    quadrant_cop_output_root=None,
    weight_kg=None,
    target_fps=2,
    image_ext=".png",
):
    """Old entry point: extract frames from a video at target_fps, then
    run_pipeline_on_frames() on them (kept for scripts / old sessions)."""
    print('started')

    frames_saved = extract_frames(
        video_path=video_path,
        output_dir=frames_output_dir,
        target_fps=target_fps,
        image_ext=image_ext,
    )

    print('done with frames doing processing')

    out = run_pipeline_on_frames(
        frames_output_dir, cop_output_root, max_output_root, cg_csv_path, cg_image_path,
        quadrant_cop_output_root=quadrant_cop_output_root, weight_kg=weight_kg, image_ext=image_ext,
    )
    out.update(video_path=video_path, frames_saved=frames_saved)
    return out


QUADRANT_COLORS = ((255, 255, 0), (0, 215, 255), (174, 240, 105), (129, 64, 255))
QUADRANT_LABELS = ("Q1", "Q2", "Q3", "Q4")


def draw_quadrant_cops(image, maps):
    """Copy of `image` with the quadrant lines and the four quadrant COPs (from the raw pressure map)."""
    out = image.copy()
    h, w = out.shape[:2]
    cv2.line(out, (w // 2, 0), (w // 2, h - 1), (255, 255, 255), 2, cv2.LINE_AA)
    cv2.line(out, (0, h // 2), (w - 1, h // 2), (255, 255, 255), 2, cv2.LINE_AA)
    radius = max(5, int(round(min(w, h) * 0.015)))
    for i, point in enumerate(P.quadrant_cops(maps)):
        if point is None:
            continue
        x, y = point
        px = int(round(x * w / max(maps["width"], 1)))
        py = int(round(y * h / max(maps["height"], 1)))
        color = QUADRANT_COLORS[i]
        cv2.circle(out, (px, py), radius + 2, (15, 15, 15), -1, cv2.LINE_AA)
        cv2.circle(out, (px, py), radius, color, -1, cv2.LINE_AA)
        cv2.putText(out, QUADRANT_LABELS[i], (px + radius + 4, py - radius - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, max(0.5, min(w, h) / 800.0),
                    color, 2, cv2.LINE_AA)
    return out


def _quadrant_job(args):
    """One frame: draw + save its four-quadrant COP image and return its Static Info record.

    The pressure maps are computed once and used for both (the old code computed them twice).
    Module level so a worker process can run it.
    """
    i, path, out_path, weight_kg, images = args
    image = P.read_image(path)
    maps = P.compute_pressure_maps(path, weight_kg, image=image)
    if image is None or maps is None:
        return None
    cv2.imwrite(out_path, draw_quadrant_cops(image, maps))
    info = P.region_static_info(maps)
    if info is None:
        return None
    return {"index": i, "frame": os.path.basename(path), "images": images, "info": info}


def save_quadrant_cop_images(frames_output_dir, output_dir, weight_kg, image_ext=".png"):
    """Save one four-quadrant COP overlay per raw extracted frame.

    The calculation is performed here, during data processing, from the raw
    heatmap frame. Data Retrieval only loads these saved images.
    Frames are processed on worker processes (core/parallel.py); the output is identical
    to the serial run.
    """
    from core import parallel
    os.makedirs(output_dir, exist_ok=True)
    paths = sorted(
        os.path.join(frames_output_dir, f)
        for f in os.listdir(frames_output_dir)
        if f.lower().endswith(image_ext.lower())
    )
    jobs = [(i, path, os.path.join(output_dir, os.path.basename(path)), weight_kg,
             {"frame": os.path.basename(path), "cop": os.path.basename(path),
              "max": os.path.basename(path), "cop4q": os.path.basename(path)})
            for i, path in enumerate(paths)]
    records = parallel.map_ordered(_quadrant_job, jobs)

    # Static Info is precomputed during collection, never during retrieval.
    try:
        info_root = os.path.dirname(output_dir)
        info_file = os.path.join(info_root, "StaticInfo_EyesOpen.json" if "EyesOpen" in os.path.basename(output_dir) else "StaticInfo_EyesClosed.json")
        # the record's "index" is the frame's position among ALL frames (as before)
        P.write_region_static_info_series(records, info_file)
    except Exception as exc:
        print(f"Static Info precomputation warning: {exc}")



if __name__ == "__main__":

    '''run_pipeline_on_video(
        video_path=VIDEO_PATH,
        frames_output_dir=FRAMES_OUTPUT_DIR,
        cop_output_root=COP_OUTPUT_ROOT,
        max_output_root=MAX_OUTPUT_ROOT,
        target_fps=TARGET_FPS,
        image_ext=IMAGE_EXT,
    )'''
    run_pipeline_on_video(

    video_path=
        r"C:\Users\91935\website\research internship\Dept_Data_Analysis\Dept Data\Our_Pipeline_outputs\Sanjeevi\Postural_Analysis\17-09-2026_11-08\video_EyesOpen_Sanjeevi_82.0kg_17-09-2026_11-08.mp4",

    frames_output_dir=
        os.path.join(
            r"C:\Users\91935\website\research internship\Dept_Data_Analysis\Dept Data\Our_Pipeline_outputs\Sanjeevi\Postural_Analysis\17-09-2026_11-08",
            "Frames_EyesOpen1"
        ),

    cop_output_root=
        os.path.join(
            r"C:\Users\91935\website\research internship\Dept_Data_Analysis\Dept Data\Our_Pipeline_outputs\Sanjeevi\Postural_Analysis\17-09-2026_11-08",
            "COP_EyesOpen_Sanjeevi_82.0kg1"
        ),

    max_output_root=
        os.path.join(
            r"C:\Users\91935\website\research internship\Dept_Data_Analysis\Dept Data\Our_Pipeline_outputs\Sanjeevi\Postural_Analysis\17-09-2026_11-08",
            "MAX_EyesOpen_Sanjeevi_82.0kg1"
        ),

    target_fps=2,

    image_ext=".png",

    cg_csv_path=
        os.path.join(
            r"C:\Users\91935\website\research internship\Dept_Data_Analysis\Dept Data\Our_Pipeline_outputs\Sanjeevi\Postural_Analysis\17-09-2026_11-08",
            "Eyes_open_CG_variation_csv1.csv"
        ),

    cg_image_path=
        os.path.join(
            r"C:\Users\91935\website\research internship\Dept_Data_Analysis\Dept Data\Our_Pipeline_outputs\Sanjeevi\Postural_Analysis\17-09-2026_11-08",
            "Eyes_open_CG_variation_plot1.png"
        )
)