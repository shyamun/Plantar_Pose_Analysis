"""OpenPose (BODY_25) pose estimation for the camera clips - from Gait Pose Studio.

    engine.py     the network (OpenCV DNN) and how its maps become one skeleton
    tracker.py    follows the person with a box, so the network sees fewer pixels (the speed-up)
    analysis.py   joint angles and posture / sway / marching / walking parameters per camera view, gap filling,
                  smoothing, quality figures, CSV / Excel (1.2: every parameter, summary and folder tables)
    media.py      reading clips, drawing the skeleton, analysing and exporting videos
    clips.py      the camera clips of a session and where their results are kept
    models.py     the model files: found on this PC, copied or downloaded
"""
