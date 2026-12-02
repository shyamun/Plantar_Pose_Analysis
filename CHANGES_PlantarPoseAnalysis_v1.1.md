# Plantar Pose Analysis 1.1 — pipeline + OpenPose + Predictor + Google Drive

One application with all four parts:

1. **Original plantar pipeline** — Static, Postural, Spot Marching, Dynamic; local saving per patient; Data
   Retrieval / Processing; reports. Unchanged.
2. **OpenPose** — the 1.0 integration (cameras, BODY_25, Pose Analysis page, live view). Unchanged.
3. **Predictor** — taken complete from *PlantarAnalysisFramework v38.17* (the "v38_19 GoogleDrive Settings Fix"
   zip). Unchanged: architecture, `Predictor_Reference_Data`, preprocessing, the 42 Spot Marching features,
   models, prediction output, UI and workflow.
4. **Google Drive** — redesigned: direct connection with each user's own Google account (OAuth 2.0 + PKCE), the
   developer's OAuth client shipped with the app, per-Windows-user encrypted token, automatic background upload
   that mirrors the local folders.

Base: **ZIP 1 = Plantar Pose Analysis 1.0** (app name, shortcut, launcher, settings, OpenPose kept as they are).

---

## 1. How the merge was done

Both zips descend from Plantar Analysis Framework **v38.11**. A three-way merge was made with v38.11 as the common
base, ZIP 1 as "ours" and ZIP 2 as "theirs", so every change of each side is applied once and nothing is copied
over blindly. Every result was then read and checked by hand.

### Integration map

| Area | ZIP 1 (base) | ZIP 2 (v38.17) | In 1.1 |
|---|---|---|---|
| Pipeline modules (`static_module`, `posturography_module`, `core/processing`, `core/render`, …) | v38.11 + OpenPose hooks | v38.11 | ZIP 1 (identical pipeline code in both) |
| OpenPose: `pose/`, `core/camera.py`, `core/mat_hub.py`, `ui/live_panels.py`, `ui/pose_*.py`, `models/` | yes | – | ZIP 1, untouched |
| Predictor: `core/predictor.py`, `core/session_predictor.py`, `core/spot_features.py`, `ui/predict_control.py`, `tools/spot_marching_pipeline.py`, `Predictor_Reference_Data/`, `PREDICTOR_SETUP.md`, `CHANGES_v38_12…17`, `tests/test_v38_16_predictor.py` | – | yes | ZIP 2, unchanged (one line added, §3) |
| Settings → Predictor tab (`ui/settings_dialog.py`, ~500 lines) | – | yes | ZIP 2, unchanged (one block added, §3) |
| Google Drive: `core/cloud_storage.py`, Settings → Cloud Storage | – | v38.18 version | **rewritten** (§4) |

### Shared modules changed on both sides, and how they were merged

| File | ZIP 1 change | ZIP 2 change | Result |
|---|---|---|---|
| `ui/settings_dialog.py` | Live view toggles, *Cameras & Pose* tab | *Predictor*, *Cloud Storage* tabs | all tabs: General, Cameras & Pose, …, Defaults, Predictor, Cloud Storage; the v38.18 Cloud tab replaced by the new panel |
| `ui/retrieval_page.py` | *Pose* button in the session header | *Predict* control beside *Open folder* | `[Pose] [Predict + result] [Open folder] [Print report]` |
| `ui/main_window.py` | 4th page, devices, pose queue | `sync_cloud_session` | both; `sync_cloud_session` now hands the session to the new upload manager |
| `ui/collection_page.py`, `ui/dynamic_collection.py` | camera recording | cloud sync after Static / Spot / Dynamic | both, + Postural (was missing), + after camera clips |
| `ui/processing_manager.py` | – | cloud sync after processing | kept, fixed for batches (§2) |
| `app_settings.py` | live view / camera / pose keys | `cloud_*` keys | camera keys kept; `cloud_*` keys removed (per-user file now, §4) |
| `main.py` | identity, webcam env, temp cleanup | scikit-learn / joblib start-up check | both |
| `core/sessions.py` | – | `Predictor` folder is not a patient | ZIP 2 |
| `ui/icons.py` | – | predictor icons | ZIP 2 + cloud / link / sign-out icons |
| `requirements.txt`, `.spec`, `README.md` | OpenPose | predictor + Google | consolidated |

## 2. Problems found in ZIP 2 (v38.17 / v38.18) and what was done

| Problem | Effect | Fix |
|---|---|---|
| Settings called `CS.connect_and_list_folders(...)`, but `core/cloud_storage.py` only had `connect_and_list` | *Connect / Refresh folders* always ended in "Connection failed" | the connection was rewritten (§4) |
| `app_settings.DEFAULTS["cloud_drive_link"]` held a personal Drive folder link | every new user started with that folder | removed; nothing personal is built in |
| Each user had to create an OAuth client and select its JSON file | against the requirement | developer's client shipped once (`config/`) |
| The token was written in plain text to `google_drive_token.json` in the app's settings folder | refresh token readable by anyone using that folder; shared between Windows users | DPAPI-encrypted, per Windows user |
| Every sync uploaded every file again | slow; Drive revisions piling up | size + MD5 comparison, only new / changed files |
| Postural sessions were not uploaded when they were saved | only after processing | uploaded when the test (and its video) is saved |
| Batch processing (*Process all*) never triggered an upload | the `sync` call sat after an early `return` for batch jobs | moved before it |
| Temporary processed data (deleted when you leave the session) was uploaded | Drive filled with data that is gone locally | left out while it is temporary; uploaded when *Keep* makes it permanent |
| A session outside the data folder fell back to its bare name | it would land in the Drive root | refused: only *patient / test / session* folders inside the data folder |
| `create_desktop_shortcut.py` did not install scikit-learn / joblib, which `main.py` requires | a fresh PC: setup "OK", app refuses to start | added to the setup's package list (with the Google libraries) |
| Folder list showed only the linked folder's direct subfolders | no navigation | open / up / use this folder (§4) |

Nothing in the Predictor's own logic needed a change: its 11 tests (including "every one of the 42 features equals
the number printed in the session's report PDF") pass in the merged app.

## 3. Predictor in the merged app

* Same code and data as v38.17. Two additions, both about uploading: the session is uploaded again after
  **Predict** saves `predictor_result.json` (`ui/predict_control.py`, 3 lines) and after **Predict all sessions**
  (`ui/settings_dialog.py`, 4 lines).
* It receives the real Spot Marching parameters: `core/spot_features.py` computes the session's 42 report numbers
  from the processed session with the report's own code and Settings. Checked on a Spot Marching session recorded
  in the merged app **with the camera on** (`Camera/`, `Postural/Camera/`, pose results inside the session): 42 of
  42 features computed, none missing, prediction made (built-in model "Spot Marching · reference data").
  The camera folders do not interfere: the predictor reads only the mat recordings and processed data.
* OpenPose and the Predictor share nothing but the session folder; the pose queue and a prediction ran in the same
  app run without affecting each other.

## 4. Google Drive — the new design

### Developer, once
One OAuth client of type **Desktop app** (Google Cloud Console, Drive API enabled) saved as
`config/google_oauth_client.json`. Without it the Cloud Storage tab says so — it never shows a fake connection.
`config/google_oauth_client.example.json` shows the format. Full steps: `GOOGLE_DRIVE_SETUP.md`, part A.

### User — Settings → Cloud Storage, in this order
1. **Google Drive Folder Link** (any link form; the folder id — and a resource key — is taken from it)
2. **Google Account Email**
3. **Connect Google Drive** — Google's page in the default browser; authorization code + **PKCE**, answer on
   `127.0.0.1:<free port>`, `state` checked; the account that signed in must be the email of step 2 (Gmail dot /
   `+tag` forms accepted), otherwise the grant is revoked and nothing is kept; *Cancel*, *Copy sign-in link*,
   *Disconnect*
4. **Retrieve Folders** — validates the linked folder for this account, lists its subfolders; open / up / *Use
   this folder*; view-only folders are marked and refused; folders in shared drives are listed with the shared-drive parameters of the API (not tried on a real shared drive here)
5. **Save Configuration** — email, link, folder id, name and path, connection status, *Upload every finished test
   automatically*; kept per Windows user in `%LOCALAPPDATA%\PlantarPoseAnalysis\cloud\cloud_config.json`

### Permission
`https://www.googleapis.com/auth/drive` — the smallest scope that can open a *pasted* folder, list its subfolders
and add files to it (`drive.file` only reaches files the app created). Drive's own per-user permissions apply on top.

### Token
`%LOCALAPPDATA%\PlantarPoseAnalysis\cloud\google_token.dat`, encrypted with Windows DPAPI (only this Windows user
on this PC can decrypt it); the client secret is not stored in it. No token, code or secret is ever logged: the
OAuth / HTTP libraries are kept above DEBUG level and the upload log filters token-like strings.

### Upload (`core/cloud_storage.sync_session`, `ui/cloud_manager.py`)
* Mirror: `<chosen folder>/<patient>/<Static_Analysis | Postural_Analysis | Spot_Marching_Analysis |
  Dynamic_Analysis>/<session>/…` — exactly the local layout.
* When: test saved (all four tests), camera clips moved in, processing done (single and batch), processed data
  kept, pose results written, prediction saved.
* Never incomplete: waits while Data Collection saves the session, while Data Processing works on it or while its
  camera clips are moved; leaves out files changed in the last 3 s, the result files of a clip being analysed and
  temporary processed data; such sessions are simply tried again.
* No duplicates: folders found by name before one is made (with existing duplicates the oldest is used); same
  size + MD5 = skipped; changed = same Drive file updated; new = created. A per-session manifest avoids re-reading
  unchanged files.
* Large files: resumable upload in 8 MB chunks; after a broken chunk Drive is asked how much arrived.
* Errors: network / 429 / 5xx retried (exponential back-off), then the session is marked failed and retried by
  itself after 1, 5, 15 min and at the next start; other errors wait for **Retry failed uploads**. Status bar chip
  (*Drive · Asha · 3/12*, *Drive · 1 upload failed* → Retry / Settings / Log), toast, `cloud_sync.log`.
* One session at a time in a background thread; the GUI never waits. Nothing local is changed or deleted, nothing
  on Drive is deleted.

## 5. Dependencies (`requirements.txt`)

Kept: everything of 1.0 (PySide6, numpy, opencv-python ≥ 4.8, matplotlib, scipy, pandas, openpyxl, pillow,
pyserial, reportlab, imageio-ffmpeg). Added from ZIP 2: scikit-learn ≥ 1.3, joblib ≥ 1.3, xgboost ≥ 2.0 (optional
algorithm, as in ZIP 2). Google: **google-auth ≥ 2.29, google-auth-oauthlib ≥ 1.2.1, requests**.
Dropped: `google-api-python-client`, `google-auth-httplib2` — the Drive REST calls go through google-auth's
authorised `requests` session (a smaller install, no discovery documents to bundle in the .exe, and testable
against a local stand-in). OpenPose needs no extra package (OpenCV DNN); its model ships in `models/body_25`.

## 6. Files

**New (vs 1.0):** `core/cloud_storage.py` (rewritten), `ui/cloud_manager.py`, `ui/cloud_settings.py`,
`config/google_oauth_client.example.json`, `GOOGLE_DRIVE_SETUP.md` (rewritten), `tests/test_cloud_storage.py`,
`tests/test_cloud_gui.py`, `tests/fake_drive.py`, `tests/conftest.py`, this file — and from ZIP 2:
`core/predictor.py`, `core/session_predictor.py`, `core/spot_features.py`, `ui/predict_control.py`,
`tools/spot_marching_pipeline.py`, `Predictor_Reference_Data/` (2 CSV), `PREDICTOR_SETUP.md`,
`tests/test_v38_16_predictor.py`, `CHANGES_v38_12 … v38_18`.

**Modified (vs 1.0):** `app_info.py` (1.1), `app_settings.py`, `main.py`, `core/sessions.py`, `ui/main_window.py`,
`ui/settings_dialog.py`, `ui/retrieval_page.py`, `ui/collection_page.py`, `ui/dynamic_collection.py`,
`ui/processing_manager.py`, `ui/pose_manager.py` (a `finished` signal), `ui/predict_control.py`, `ui/icons.py`,
`create_desktop_shortcut.py`, `build_exe.py`, `PlantarPoseAnalysis.spec`, `requirements.txt`, `README.md`.

Launch / shortcut scripts kept: `PlantarPoseAnalysis.pyw`, `Create Desktop Shortcut.bat` (CRLF),
`Build EXE.bat`. Everything uses paths relative to the app folder, so it runs from any folder it is extracted to.

## 7. Validation

**Automated tests — 189 passed, 0 failed, in the merged app** (Linux, Python 3.13, Qt offscreen; the 52
Drive / Predictor / OpenPose tests were run again inside a fresh extraction of the zip — 52 passed): the 137 pipeline tests of v38.11, the 12 OpenPose / camera / live-view tests of 1.0, the 11
Predictor tests of v38.17, and 29 new Google Drive tests:
* link parsing (6 link forms, 4 wrong ones), account matching, client-file checks (missing, example, Web type);
* sign-in: PKCE S256 verified by the stand-in token endpoint, scope / offline access / login hint / loopback
  redirect checked, token stored with owner-only rights, wrong account → nothing kept + grant revoked, access
  denied, cancel, Drive permission unticked, forged `state`, expired access token refreshed, revoked grant →
  "connect again";
* folders: subfolders over several pages, view-only folder, folder not shared with the account, My Drive;
* upload: exact mirror, second run uploads nothing, changed file updates the same Drive file (new revision), new
  file added, second patient beside the first, existing duplicate folders reused, 900 KB file in chunks with a
  chunk cut half-way, 503 retried / 400 not retried, non-session folders refused, files being written and excluded
  paths wait, view-only destination refused before anything is created, Spot Marching `Postural/` uploads the
  whole session, no token / code in the log;
* window: the five steps in the required order, no fake connection without the developer's client, connect →
  retrieve → open subfolder → up → use → save → a Static test is uploaded by itself with exactly its local files,
  a refused upload is listed as failed and Retry uploads it, without duplicate folders.

**End-to-end run (one app session):** Spot Marching + its Postural test with a (replayed) camera → OpenPose (real
BODY_25 model) on all 6 clips, person found in 100 % of frames → Data Processing → Predictor: 42/42 features,
"Patient · 58.7 % confidence" shown beside Open folder → Google Drive: 827 local files, 827 on Drive, none missing,
none extra (camera clips, pose results, processed frames, `predictor_result.json` included).

**Not tested here — needs what this environment does not have:**
* **real Google sign-in and the real Drive API**: there is no developer OAuth client, no Google account and no
  browser here. Everything on the app's side was tested against a local stand-in that speaks the same REST /
  OAuth protocol; the first real connection should be checked once on the lab PC after Part A;
* **Windows DPAPI token encryption** (written with ctypes, standard calls; Linux uses an owner-only file);
* the real pressure mat, a real webcam / Raspberry Pi stream, creating the Windows shortcut, the .exe build.

## 8. Limitations

* External OAuth apps in *Testing* status: Google ends refresh tokens after 7 days (users press *Connect Google
  Drive* again; the app says so). Internal (Workspace) apps do not have this limit. Publishing to many external
  users needs Google's verification for the restricted Drive scope.
* A Windows account = one Google connection. People sharing one Windows account share its Google connection.
* Uploads mirror additions and changes only; files deleted locally stay on Drive (by design: nothing is deleted).
* Two tests of one patient started within the same minute share a session folder (pipeline naming, unchanged);
  both are uploaded into that folder.
* The Predictor's own scope note still applies: a screening estimate (ROC-AUC ≈ 0.67 under patient-grouped
  cross-validation), not a diagnosis.
