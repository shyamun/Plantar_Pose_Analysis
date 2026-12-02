"""Google Drive cloud storage (core/cloud_storage.py) against a local stand-in of the Drive REST API and of
Google's OAuth token endpoint (tests/fake_drive.py). Real Google servers are NOT contacted: what is tested is
this app's side of the protocol - PKCE sign-in, account check, token storage, folder browsing, the mirrored
upload with de-duplication / updates / resumable chunks / retries, and what is refused."""
import hashlib
import json
import logging
import os
import stat
import threading
import time
import urllib.parse
import urllib.request

import pytest

pytest.importorskip("google.auth")
pytest.importorskip("google_auth_oauthlib")

from core import cloud_storage as CS                     # noqa: E402
from fake_drive import FakeDrive                          # noqa: E402

CLIENT_ID = "1234567890-abcdefghijklmnop.apps.googleusercontent.com"


@pytest.fixture
def fake(tmp_path, monkeypatch):
    drive = FakeDrive(email="ravi.lab@gmail.com", name="Ravi")
    monkeypatch.setenv("PLANTAR_CLOUD_DIR", str(tmp_path / "cloud"))
    monkeypatch.setenv("OAUTHLIB_INSECURE_TRANSPORT", "1")      # the stand-in token endpoint is plain http
    monkeypatch.setattr(CS, "DRIVE_API", drive.base + "/drive/v3")
    monkeypatch.setattr(CS, "UPLOAD_API", drive.base + "/upload/drive/v3")
    monkeypatch.setattr(CS, "REVOKE_URI", drive.base + "/revoke")
    client = {"installed": {"client_id": CLIENT_ID, "client_secret": "dev-secret",
                            "auth_uri": drive.base + "/auth", "token_uri": drive.base + "/token",
                            "redirect_uris": ["http://localhost"]}}
    path = tmp_path / "google_oauth_client.json"
    path.write_text(json.dumps(client))
    monkeypatch.setenv("PLANTAR_GOOGLE_OAUTH_CLIENT", str(path))
    yield drive
    drive.close()


def consent(drive, answer=None, delay=0.3):
    """Stands in for the user in the browser: Google redirects back to the app's loopback address."""
    seen = {}

    def opener(url):
        q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(url).query).items()}
        seen.update(q)

        def go():
            time.sleep(delay)
            params = dict(answer or {"code": "auth-code-1"})
            params.setdefault("state", q["state"])
            if "code" in params:
                drive.codes[params["code"]] = q["code_challenge"]
            urllib.request.urlopen(q["redirect_uri"] + "?" + urllib.parse.urlencode(params), timeout=5).read()

        threading.Thread(target=go, daemon=True).start()
        return True

    return opener, seen


def connected(fake):
    opener, _ = consent(fake)
    return CS.connect("ravi.lab@gmail.com", open_browser=opener)


# ---------------------------------------------------------------------------------------------------- basics
@pytest.mark.parametrize("link, fid, key", [
    ("https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz?usp=sharing", "1AbCdEfGhIjKlMnOpQrStUvWxYz", ""),
    ("https://drive.google.com/drive/u/1/folders/0BxYz_-1234567890abc", "0BxYz_-1234567890abc", ""),
    ("https://drive.google.com/open?id=1qwertyuiopASDFG", "1qwertyuiopASDFG", ""),
    ("https://drive.google.com/drive/folders/1qwertyuiopASDFG?resourcekey=0-AbC_d", "1qwertyuiopASDFG", "0-AbC_d"),
    ("1qwertyuiopASDFGhjkl", "1qwertyuiopASDFGhjkl", ""),
    ("https://drive.google.com/drive/my-drive", "root", ""),
])
def test_folder_links(link, fid, key):
    assert CS.extract_folder_id(link) == (fid, key)


@pytest.mark.parametrize("bad", ["", "hello", "https://drive.google.com/file/d/1abcdefghijklmn/view",
                                 "https://docs.google.com/spreadsheets/d/1abcdefghijklmn/edit"])
def test_bad_folder_links(bad):
    with pytest.raises(ValueError):
        CS.extract_folder_id(bad)


def test_same_account():
    assert CS.same_account("Ravi.Lab@gmail.com", "ravilab@googlemail.com")
    assert CS.same_account("ravi.lab+plantar@gmail.com", "ravi.lab@gmail.com")
    assert not CS.same_account("ravi.lab@nitk.edu.in", "ravilab@nitk.edu.in")       # only Gmail ignores dots
    assert not CS.same_account("", "")


def test_client_config_is_needed(tmp_path, monkeypatch):
    monkeypatch.setenv("PLANTAR_GOOGLE_OAUTH_CLIENT", str(tmp_path / "missing.json"))
    with pytest.raises(CS.CloudNotConfigured):
        CS.load_client_config()
    example = os.path.join(os.path.dirname(CS.__file__), "..", "config", "google_oauth_client.example.json")
    monkeypatch.setenv("PLANTAR_GOOGLE_OAUTH_CLIENT", example)
    with pytest.raises(CS.CloudNotConfigured):                    # the shipped example is not a client
        CS.load_client_config()
    web = tmp_path / "web.json"
    web.write_text(json.dumps({"web": {"client_id": CLIENT_ID, "client_secret": "x"}}))
    with pytest.raises(CS.CloudNotConfigured, match="Desktop"):
        CS.load_client_config(str(web))


# ---------------------------------------------------------------------------------------------------- sign-in
def test_connect_signs_in_with_pkce_and_keeps_the_token(fake, tmp_path):
    opener, seen = consent(fake)
    info = CS.connect("Ravi.Lab@gmail.com", open_browser=opener)
    assert info["email"] == "ravi.lab@gmail.com"
    # what was asked of Google: the Drive scope, offline access, the entered account, PKCE S256, loopback
    assert seen["scope"] == "https://www.googleapis.com/auth/drive" and seen["access_type"] == "offline"
    assert seen["login_hint"] == "Ravi.Lab@gmail.com" and seen["code_challenge_method"] == "S256"
    assert seen["redirect_uri"].startswith("http://127.0.0.1:")
    store = CS.TokenStore()
    token = store.load()
    assert token["refresh_token"] == fake.refresh_token and token["email"] == "ravi.lab@gmail.com"
    assert token["client_id"] == CLIENT_ID and "client_secret" not in token
    assert os.path.dirname(store.path) == str(tmp_path / "cloud")
    if os.name != "nt":
        assert stat.S_IMODE(os.stat(store.path).st_mode) == 0o600
    assert CS.stored_account() == "ravi.lab@gmail.com"


def test_connect_refuses_another_account(fake):
    fake.email = "someone.else@gmail.com"
    opener, _ = consent(fake)
    with pytest.raises(CS.CloudAccountMismatch, match="someone.else@gmail.com"):
        CS.connect("ravi.lab@gmail.com", open_browser=opener)
    assert CS.TokenStore().load() is None                       # nothing kept
    assert fake.refresh_token in fake.revoked                    # and the grant handed back to Google


def test_connect_denied_cancelled_and_without_drive_permission(fake):
    opener, _ = consent(fake, answer={"error": "access_denied"})
    with pytest.raises(CS.CloudAuthError, match="denied"):
        CS.connect("ravi.lab@gmail.com", open_browser=opener)
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    with pytest.raises(CS.CloudCancelled):
        CS.connect("ravi.lab@gmail.com", open_browser=lambda url: True, cancel=cancel)
    fake.granted_scope = "openid"                                # the user unticked Drive on Google's page
    opener, _ = consent(fake)
    with pytest.raises(CS.CloudAuthError, match="not granted"):
        CS.connect("ravi.lab@gmail.com", open_browser=opener)
    assert CS.TokenStore().load() is None


def test_state_mismatch_is_refused(fake):
    opener, _ = consent(fake, answer={"code": "auth-code-2", "state": "forged"})
    with pytest.raises(CS.CloudAuthError, match="state"):
        CS.connect("ravi.lab@gmail.com", open_browser=opener)


def test_expired_access_token_is_refreshed_and_revoked_grant_asks_to_reconnect(fake):
    connected(fake)
    store = CS.TokenStore()
    token = store.load()
    token["expiry"] = "2020-01-01T00:00:00"                     # long expired: google-auth refreshes it
    store.save(token)
    drive = CS.open_drive("ravi.lab@gmail.com")
    assert drive.about()["user"]["emailAddress"] == "ravi.lab@gmail.com"
    assert ("POST", "/token") in fake.requests
    fake.refresh_token = "1//a-new-grant-elsewhere-abcdefghij"   # the stored one is no longer valid
    store.save(token)
    with pytest.raises(CS.CloudReconnectNeeded):
        CS.open_drive("ravi.lab@gmail.com").about()


def test_open_drive_checks_the_account(fake):
    connected(fake)
    with pytest.raises(CS.CloudAccountMismatch):
        CS.open_drive("another.person@gmail.com")
    CS.disconnect()
    with pytest.raises(CS.CloudReconnectNeeded):
        CS.open_drive("ravi.lab@gmail.com")


# ---------------------------------------------------------------------------------------------------- folders
def test_folder_browsing_respects_permissions(fake):
    connected(fake)
    clinic = fake.folder("Clinic Data")
    for name in ("Plantar", "Gait", "Archive", "Old"):
        fake.folder(name, clinic)
    viewonly = fake.folder("Shared with me (view only)")
    fake.readonly.add(viewonly)
    hidden = fake.folder("Not shared with me")
    fake.files[hidden]["hidden"] = True
    drive = CS.open_drive("ravi.lab@gmail.com")
    root = CS.open_folder(drive, clinic)
    assert root["name"] == "Clinic Data" and root["can_add"]
    subs = CS.subfolders(drive, clinic)                          # 4 items over 2 pages
    assert [s["name"] for s in subs] == ["Archive", "Gait", "Old", "Plantar"]
    assert not CS.open_folder(drive, viewonly)["can_add"]
    with pytest.raises(CS.DriveError, match="does not exist"):
        CS.open_folder(drive, hidden)
    assert CS.open_folder(drive, "root")["name"] == "My Drive"


# ---------------------------------------------------------------------------------------------------- sync
def make_session(base, patient="Asha", test="Static_Analysis", stamp="17-11-2026_10-00", extra=True, age=60):
    folder = base / patient / test / stamp
    (folder / "Camera").mkdir(parents=True)
    (folder / "static_snapshot.png").write_bytes(b"\x89PNG" + os.urandom(3000))
    (folder / "static_adc.csv").write_text("a,b\n1,2\n")
    (folder / "Camera" / "front_side_Static.jpg").write_bytes(os.urandom(5000))
    if extra:
        (folder / "~$lock.xlsx").write_bytes(b"x")              # Office lock file: never uploaded
        (folder / "notes.tmp").write_bytes(b"x")
    old = time.time() - age
    for root, _d, files in os.walk(folder):
        for f in files:
            os.utime(os.path.join(root, f), (old, old))
    return folder


def test_sync_mirrors_the_local_layout_without_duplicates(fake, tmp_path):
    connected(fake)
    base = tmp_path / "data"
    s1 = make_session(base)
    other = make_session(base, patient="Bharath", stamp="17-11-2026_11-00")
    dest = fake.folder("Clinic Data")
    state = CS.SyncState()
    r = CS.sync_session(str(s1), str(base), dest, email="ravi.lab@gmail.com", state=state)
    assert r["uploaded"] == 3 and r["skipped"] == 0 and r["drive_path"] == "Clinic Data/Asha/Static_Analysis/17-11-2026_10-00"
    tree = fake.tree(dest)
    assert sorted(tree) == ["Asha/Static_Analysis/17-11-2026_10-00/Camera/front_side_Static.jpg",
                            "Asha/Static_Analysis/17-11-2026_10-00/static_adc.csv",
                            "Asha/Static_Analysis/17-11-2026_10-00/static_snapshot.png"]
    assert tree["Asha/Static_Analysis/17-11-2026_10-00/static_snapshot.png"] == (s1 / "static_snapshot.png").read_bytes()
    assert "Bharath" not in str(sorted(tree))                    # only the session asked for
    # again: nothing uploaded, nothing duplicated
    uploads = fake.uploads
    r = CS.sync_session(str(s1), str(base), dest, email="ravi.lab@gmail.com", state=state)
    assert r["uploaded"] == r["updated"] == 0 and r["skipped"] == 3 and fake.uploads == uploads
    # processed again: a changed file updates the same Drive file, a new file is added
    csv_id = fake.path_ids("Asha", "Static_Analysis", "17-11-2026_10-00", "static_adc.csv", parent=dest)
    (s1 / "static_adc.csv").write_text("a,b\n1,2\n3,4\n")
    (s1 / "COP_EyesOpen.png").write_bytes(os.urandom(2000))
    old = time.time() - 60
    for name in ("static_adc.csv", "COP_EyesOpen.png"):
        os.utime(s1 / name, (old, old))
    r = CS.sync_session(str(s1), str(base), dest, email="ravi.lab@gmail.com", state=state)
    assert r["updated"] == 1 and r["uploaded"] == 1 and r["skipped"] == 2
    assert fake.path_ids("Asha", "Static_Analysis", "17-11-2026_10-00", "static_adc.csv", parent=dest) == csv_id
    assert fake.files[csv_id]["revisions"] == 2 and fake.files[csv_id]["content"] == b"a,b\n1,2\n3,4\n"
    # the second patient goes next to the first, into the same test folder structure
    CS.sync_session(str(other), str(base), dest, email="ravi.lab@gmail.com", state=state)
    assert len(fake.children(dest, "Asha")) == 1 and len(fake.children(dest, "Bharath")) == 1


def test_existing_duplicate_folders_are_reused(fake, tmp_path):
    connected(fake)
    base = tmp_path / "data"
    s1 = make_session(base, extra=False)
    dest = fake.folder("Clinic Data")
    first = fake.folder("Asha", dest)                             # two "Asha" folders already in Drive
    fake.folder("Asha", dest)
    r = CS.sync_session(str(s1), str(base), dest, email="ravi.lab@gmail.com")
    assert r["duplicates"] == ["Asha"]
    assert fake.children(first, "Static_Analysis") and len(fake.children(dest, "Asha")) == 2   # none made


def test_large_file_is_sent_in_chunks_and_survives_a_lost_chunk(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(CS, "SIMPLE_UPLOAD_MAX", 300_000)
    monkeypatch.setattr(CS, "CHUNK", 256 * 1024)
    connected(fake)
    base = tmp_path / "data"
    s1 = make_session(base, test="Postural_Analysis", extra=False)
    video = s1 / "video_EyesOpen.mp4"
    data = os.urandom(900_000)
    video.write_bytes(data)
    old = time.time() - 60
    os.utime(video, (old, old))
    fake.fail_chunk_at = 256 * 1024                               # the second chunk is cut half-way
    dest = fake.folder("Clinic Data")
    drive = CS.open_drive("ravi.lab@gmail.com")
    drive.sleep = lambda _s: None
    r = CS.sync_session(str(s1), str(base), dest, email="ravi.lab@gmail.com", drive=drive)
    assert r["uploaded"] == 4
    up = fake.tree(dest)["Asha/Postural_Analysis/17-11-2026_10-00/video_EyesOpen.mp4"]
    assert hashlib.md5(up).hexdigest() == hashlib.md5(data).hexdigest()


def test_transient_errors_are_retried_permanent_ones_are_not(fake, tmp_path):
    connected(fake)
    base = tmp_path / "data"
    s1 = make_session(base, extra=False)
    dest = fake.folder("Clinic Data")
    drive = CS.open_drive("ravi.lab@gmail.com")
    drive.sleep = lambda _s: None
    fake.fail_uploads, fake.fail_status = 2, 503
    r = CS.sync_session(str(s1), str(base), dest, email="ravi.lab@gmail.com", drive=drive)
    assert r["uploaded"] == 3                                     # 503 twice, then fine
    s2 = make_session(base, stamp="17-11-2026_12-00", extra=False)
    fake.fail_uploads, fake.fail_status = 10, 400
    with pytest.raises(CS.DriveError) as err:
        CS.sync_session(str(s2), str(base), dest, email="ravi.lab@gmail.com", drive=drive)
    assert not err.value.transient and fake.fail_uploads == 9      # asked once, not retried


def test_what_is_never_uploaded(fake, tmp_path):
    connected(fake)
    base = tmp_path / "data"
    s1 = make_session(base, extra=False)
    dest = fake.folder("Clinic Data")
    for wrong in (base, base / "Asha", base / "Asha" / "Static_Analysis", tmp_path,
                  tmp_path / "elsewhere" / "Asha" / "Static_Analysis" / "x"):
        with pytest.raises(CS.CloudError):
            CS.sync_session(str(wrong), str(base), dest, email="ravi.lab@gmail.com")
    # a file being written right now and excluded paths wait for the next sync
    fresh = s1 / "video_EyesOpen.mp4"
    fresh.write_bytes(b"still being written")
    r = CS.sync_session(str(s1), str(base), dest, email="ravi.lab@gmail.com",
                        exclude=lambda rel: rel.startswith("Camera/"))
    assert r["waiting"] == 1 and r["uploaded"] == 2
    assert not any("Camera" in k or "video" in k for k in fake.tree(dest))
    # a view-only destination is refused before anything is made
    viewonly = fake.folder("Read only")
    fake.readonly.add(viewonly)
    with pytest.raises(CS.DriveError, match="only view"):
        CS.sync_session(str(s1), str(base), viewonly, email="ravi.lab@gmail.com")
    assert not fake.children(viewonly)


def test_spot_marching_postural_part_uploads_the_whole_session(fake, tmp_path):
    connected(fake)
    base = tmp_path / "data"
    spot = make_session(base, test="Spot_Marching_Analysis", extra=False)
    (spot / "Postural").mkdir()
    (spot / "Postural" / "eyes_open.csv").write_text("1,2\n")
    old = time.time() - 60
    os.utime(spot / "Postural" / "eyes_open.csv", (old, old))
    dest = fake.folder("Clinic Data")
    r = CS.sync_session(str(spot / "Postural"), str(base), dest, email="ravi.lab@gmail.com")
    assert r["drive_path"].endswith("Asha/Spot_Marching_Analysis/17-11-2026_10-00")
    assert "Asha/Spot_Marching_Analysis/17-11-2026_10-00/Postural/eyes_open.csv" in fake.tree(dest)


def test_tokens_never_reach_the_log(fake, tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    CS.setup_log()
    connected(fake)
    base = tmp_path / "data"
    s1 = make_session(base, extra=False)
    CS.sync_session(str(s1), str(base), fake.folder("Clinic Data"), email="ravi.lab@gmail.com")
    with open(os.path.join(CS.cloud_dir(), CS.LOG_FILE), encoding="utf-8") as f:
        text = f.read() + caplog.text
    assert "uploaded" in text
    assert fake.refresh_token not in text and fake.access_token not in text and "auth-code-1" not in text
    assert CS._redact("token ya29.abcDEF-123 and 1//0gAbcdefghijklmnop") == "token ya29.<hidden> and 1//<hidden>"
