# Google Drive cloud storage — setup

Plantar Pose Analysis uploads every finished test to Google Drive **directly** (Google Drive API, OAuth 2.0).
No Google Drive for Desktop, no Google Cloud project per user, no OAuth JSON file per user:

* **Part A — the developer, once:** create one OAuth client for the app and put it in the app folder.
* **Part B — every user, once per Windows account:** paste a Drive folder link, enter the Gmail address,
  sign in with Google in the browser, choose the destination folder, save. Done.

---

## Part A — Developer: the app's OAuth client (once, ~15 minutes)

1. **Google Cloud project.** <https://console.cloud.google.com> → project selector → *New project*
   (e.g. `plantar-pose-analysis`).
2. **Enable the Drive API.** *APIs & Services → Library → Google Drive API → Enable*.
3. **OAuth consent screen** (*Google Auth Platform → Branding / Audience*, older consoles: *OAuth consent screen*).
   * App name `Plantar Pose Analysis`, support email, developer contact email.
   * **Audience** – choose one:
     * **Internal** — if every user has an account of one Google Workspace organisation (for example all
       `@nitk.edu.in` accounts, when the institute uses Google Workspace). Best choice: no Google review,
       no user limit, sign-ins do not expire after 7 days. Only accounts of that organisation can connect.
     * **External, status "Testing"** — for personal `@gmail.com` accounts. Add every user's Gmail address under
       *Test users* (up to 100). Users see "Google hasn't verified this app" → *Continue*. **In Testing, Google
       ends a sign-in after 7 days**: users then press *Connect Google Drive* again (the app says when).
     * **External, "In production"** — for many outside users. The Drive scope below is a *restricted* scope:
       Google requires app verification (and a security assessment) before unverified-app limits are lifted.
   * **Data access / Scopes:** add `https://www.googleapis.com/auth/drive`.
4. **OAuth client.** *Credentials → Create credentials → OAuth client ID → Application type: **Desktop app*** →
   name it → *Create* → **Download JSON**.
5. **Put it in the app.** Save the downloaded file as
   `PlantarPoseAnalysis_v1.1\config\google_oauth_client.json` (next to `google_oauth_client.example.json`),
   then zip / copy the folder to the users. For the stand-alone .exe, `build_exe.py` copies `config\` next to
   `PlantarPoseAnalysis.exe`. (Developers can also point `PLANTAR_GOOGLE_OAUTH_CLIENT` at the file.)
   Without this file the Cloud Storage tab says *"Google Drive is not set up in this copy of the app yet"* and
   nothing is uploaded — it never shows a fake connection.

### Why this scope

`https://www.googleapis.com/auth/drive` is the smallest Drive permission that lets the app **open a folder the
user pastes** (one the app did not create), **list its subfolders** and **add files to it**. The narrower
`drive.file` only reaches files the app created itself, so a pasted folder would be "not found". Drive still
applies each user's own permissions on top: a folder the account cannot open stays "not found", a view-only
folder cannot be chosen as the destination. The app only lists folders the user opens in Settings and only
creates / updates files inside the chosen folder. It never deletes anything on Drive.

### Is shipping the client file secure?

For an installed (desktop) app Google treats the client secret as **not confidential** — anyone could extract it
from any desktop app — so the sign-in is protected by other means, all used here: the authorisation-code flow
with **PKCE** (S256), the answer delivered only to `http://127.0.0.1:<random port>` on the same PC, a `state`
check, the user's own consent on Google's page, and the account check against the email the user entered.
The file grants nothing by itself. Do keep it out of public repositories (Google may flag a published secret),
never ship a *service-account* key instead, and if the file ever leaks: delete that OAuth client in the console,
create a new one and ship the new file (users then press *Connect Google Drive* once more).

---

## Part B — User: connect your Google Drive (Settings → Cloud Storage)

| Step | What to do |
|---|---|
| **1 Google Drive folder link** | In Google Drive open the folder for the test data, copy its link (address bar or *Share → Copy link*) and paste it. It must be a folder your account can open — your own, or one shared with you **with edit access**. |
| **2 Google account email** | Your Gmail (or Workspace) address — the account you will sign in with. |
| **3 Connect Google Drive** | Google's sign-in page opens in your browser. Choose the account of step 2, allow *"See, edit, create and delete all of your Google Drive files"*. The app checks the signed-in account is the email of step 2 (if not, nothing is kept and you are told). If no browser page opened, use *Copy sign-in link*. |
| **4 Retrieve Folders** | The folder of step 1 is checked and its subfolders listed. *Open* (or double-click) goes into a subfolder, *Up* goes back. *Use this folder* chooses the selected subfolder — or, with none selected, the folder shown. View-only folders are marked and cannot be chosen. |
| **5 Save Configuration** | Keeps the email, the link, the chosen folder (name and id), the connection status and *Upload every finished test automatically*. It stays after restarting the app. |

Then every finished test is uploaded in the background. The status bar shows **Drive · Asha · 3/12**
while it uploads, **Drive · 1 upload failed** when something went wrong (click it: *Retry failed uploads*,
*Cloud Storage settings*, *Open the upload log*).

**Several users.** Each person uses their own Windows account: the Google sign-in and the Cloud Storage
configuration are kept per Windows user (`%LOCALAPPDATA%\PlantarPoseAnalysis\cloud\`), so two people on one PC
upload to their own Drives. The sign-in is encrypted with Windows (DPAPI) — only that Windows account on that PC
can use it. *Disconnect* forgets it (and revokes it at Google); you can also remove the app's access in your
Google Account → *Security → Your connections to third-party apps*.

### What is uploaded

The Drive folder gets **the same structure as the data folder on the PC**:

```
<chosen Drive folder>/
  Asha/
    Static_Analysis/       17-11-2026_10-00/  …every file of the session…
    Postural_Analysis/     …
    Spot_Marching_Analysis/ 17-11-2026_12-48/ … Postural/ … Camera/ …
    Dynamic_Analysis/      …
```

* **What:** every file of the session — the mat recordings and their videos, the camera videos
  (`Camera/front_<test>.mp4`, `Camera/side_<test>.mp4`), the skeleton videos (`front_skeleton_<test>.mp4`,
  `side_skeleton_<test>.mp4`, once the clip is analysed), the pose tables (`Camera/pose/…csv`), processed data
  and predictions.
* **When:** after the test is saved on the PC (Static, Postural, Spot Marching with its Postural test, Dynamic),
  again after its camera clips are moved in, after processing (Data Processing), after the pose analysis of its
  clips (with its skeleton videos), after *Export skeleton video* and after a prediction — each time only what
  is new or changed is sent.
* **Never half-written files:** a session is not uploaded while Data Collection is still saving it, while Data
  Processing works on it or while its camera clips are being moved in; files written in the last few seconds and
  the results of a clip that is being analysed wait for the next round; temporary processed data (deleted when
  you leave it in Data Processing) is not uploaded.
* **No duplicates:** folders are looked up by name before one is made; a file with the same content is skipped;
  a changed file replaces the content of its Drive copy (same file; Drive keeps earlier versions in its version history for a while).
* **Only that session:** the uploader only accepts a folder that is exactly *patient / test / session* inside the
  data folder — never a whole patient, the data folder or anything outside it.
* **Never deletes:** nothing is deleted on Drive or on the PC.

### Reliability

* The test is always saved on the PC first. Google Drive problems (no internet, sign-in expired, folder gone,
  Drive full) never stop, slow down or change a test; they are shown as upload problems only.
* Uploads run in a background thread, one session at a time; big files go in resumable 8 MB chunks (a broken
  connection continues where it stopped).
* Network / Google-busy errors are retried by themselves (after 1, 5 and 15 minutes, and at the next start);
  others (sign-in expired, no edit access, …) wait for *Retry failed uploads* after you fixed the cause.
* Every upload and every failure is written to `%LOCALAPPDATA%\PlantarPoseAnalysis\cloud\cloud_sync.log`
  (*Upload log*). No password, token or sign-in code is ever written to a log.

### Troubleshooting

| Message | What to do |
|---|---|
| *Google Drive is not set up in this copy of the app yet* | The developer has not put `config\google_oauth_client.json` in the app (Part A). |
| *You signed in as … but step 2 says …* | Connect again and pick the right account on Google's page, or correct the email. |
| *Access blocked: … has not completed the Google verification process* | External app in Testing: the developer must add your address as a test user. |
| *Google Drive access has expired or was revoked* | Press *Connect Google Drive* again (in Testing this happens every 7 days). |
| *does not exist for the signed-in account* | The folder was deleted, or it is not shared with this account. |
| *may only view* | Ask the owner for edit access, or choose another folder. |
| No browser opened / it waits | *Copy sign-in link* and paste it in your browser. A firewall must allow the app to listen on 127.0.0.1 (this PC only). |
