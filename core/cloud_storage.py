"""
core/cloud_storage.py - Google Drive cloud storage: a direct connection with per-user OAuth 2.0.

Who does what
    * The DEVELOPER creates ONE OAuth client of type "Desktop app" in Google Cloud Console (Drive API enabled)
      and ships it with the app as  config/google_oauth_client.json  (GOOGLE_DRIVE_SETUP.md, part A).
      Users never see or choose an OAuth JSON file. Without that file the Cloud Storage tab says
      "not set up by the developer" - it never pretends to be connected.
    * Every USER connects his / her own Google account (Settings -> Cloud Storage -> Connect Google Drive):
      Google's sign-in page opens in the default browser; the answer comes back to this app on
      http://127.0.0.1:<free port>/ (OAuth 2.0 authorization code + PKCE, the flow Google prescribes for
      desktop apps). The signed-in account must be the email entered in Settings, else nothing is kept.
    * The token (refresh token included) is kept per WINDOWS USER in
      %LOCALAPPDATA%\\PlantarPoseAnalysis\\cloud\\google_token.dat, encrypted with Windows DPAPI: only that
      Windows account on that PC can decrypt it. It is never written to settings.json or to any log.
      The per-user Cloud Storage configuration (email, Drive folder) is kept next to it (cloud_config.json).

Permission asked: https://www.googleapis.com/auth/drive. It is the smallest Drive scope that lets the app
open a folder the user PASTES (one the app did not create), list its subfolders and add files to it -
`drive.file` only reaches files the app created itself. Drive applies the user's own permissions on top:
a folder the account cannot see is "not found", one it may only view cannot be chosen as the destination.

Drive layout = the local layout under the data folder, nothing else:
    <chosen Drive folder>/<patient>/<Static_Analysis | Postural_Analysis | Spot_Marching_Analysis |
                                     Dynamic_Analysis>/<session>/<every file and subfolder of the session>

sync_session rules
    * only a folder that IS one session of the data folder (patient / test / session) is uploaded - never a
      patient folder, the data folder or anything outside it
    * folders are looked up by name before one is created; when Drive already holds two of the same name
      (made by hand or by an older version) the oldest is used - the app never makes a second one
    * a file whose size and MD5 equal the Drive copy is skipped; a changed file updates the SAME Drive file
      (same id, Drive keeps the old revision); a new file is created
    * files written in the last few seconds, temporary files and the paths the caller excludes (data that is
      still being written, temporary processing) wait for the next sync
    * failures raise CloudError (transient ones are retried first); nothing local is ever changed or deleted
"""
import base64
import hashlib
import http.server
import json
import logging
import mimetypes
import os
import re
import secrets
import sys
import threading
import time
import urllib.parse
from datetime import datetime

log = logging.getLogger("plantar.cloud")
# libraries that write whole token responses or request URLs at DEBUG level: never below WARNING, so no
# refresh / access token or authorization code can reach a log file whatever the app's log level is
for _name in ("requests_oauthlib", "oauthlib", "google_auth_oauthlib", "urllib3", "google.auth"):
    logging.getLogger(_name).setLevel(logging.WARNING)

SCOPES = ["https://www.googleapis.com/auth/drive"]
SCOPE_TEXT = "See, edit, create and delete all of your Google Drive files"
FOLDER_MIME = "application/vnd.google-apps.folder"
GOOGLE_APPS = "application/vnd.google-apps."
DRIVE_API = "https://www.googleapis.com/drive/v3"
UPLOAD_API = "https://www.googleapis.com/upload/drive/v3"
REVOKE_URI = "https://oauth2.googleapis.com/revoke"
AUTH_URI = "https://accounts.google.com/o/oauth2/auth"
TOKEN_URI = "https://oauth2.googleapis.com/token"
CLIENT_FILE = "google_oauth_client.json"
CONFIG_FILE = "cloud_config.json"
STATE_FILE = "sync_state.json"
TOKEN_FILE_WIN = "google_token.dat"
TOKEN_FILE_OTHER = "google_token.json"
LOG_FILE = "cloud_sync.log"

SIMPLE_UPLOAD_MAX = 5 * 1024 * 1024        # larger files: resumable upload in chunks
CHUNK = 8 * 1024 * 1024                    # a multiple of 256 KiB, as Drive requires
STABLE_S = 3.0                             # a file changed less than this ago may still be being written
SIGN_IN_TIMEOUT_S = 300.0
SKIP_NAMES = {"desktop.ini", "thumbs.db", ".ds_store"}
SKIP_SUFFIXES = (".part", ".tmp", ".partial", ".crdownload", ".lock", ".swp")
ANALYSIS_KIND = {"static_analysis": "static", "postural_analysis": "postural",
                 "spot_marching_analysis": "spot_marching", "dynamic_analysis": "dynamic",
                 "static": "static", "postural": "postural", "spot_marching": "spot_marching", "dynamic": "dynamic"}
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


# =====================================================================================================
# errors
# =====================================================================================================
class CloudError(Exception):
    """A message for the user. transient=True: worth retrying by itself (network, Google busy)."""

    def __init__(self, message, transient=False):
        super().__init__(message)
        self.transient = bool(transient)


class CloudNotConfigured(CloudError):
    pass


class CloudLibrariesMissing(CloudError):
    pass


class CloudAuthError(CloudError):
    pass


class CloudAccountMismatch(CloudAuthError):
    pass


class CloudReconnectNeeded(CloudAuthError):
    pass


class CloudCancelled(CloudError):
    pass


class DriveError(CloudError):
    def __init__(self, message, status=0, reason="", transient=False):
        super().__init__(message, transient=transient)
        self.status, self.reason = int(status or 0), str(reason or "")


# =====================================================================================================
# where things are kept (per Windows user)
# =====================================================================================================
def _data_dir_name():
    try:
        from app_info import DATA_DIR_NAME
        return DATA_DIR_NAME
    except ImportError:
        return "PlantarPoseAnalysis"


def cloud_dir():
    """Per-user folder: %LOCALAPPDATA%\\PlantarPoseAnalysis\\cloud (PLANTAR_CLOUD_DIR overrides it)."""
    base = os.environ.get("PLANTAR_CLOUD_DIR")
    if not base:
        if os.name == "nt":
            root = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Local")
        else:
            root = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
        base = os.path.join(root, _data_dir_name(), "cloud")
    os.makedirs(base, exist_ok=True)
    return base


def app_dir():
    if getattr(sys, "frozen", False):
        return os.path.dirname(os.path.abspath(sys.executable))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def client_config_path():
    """The developer's OAuth client: PLANTAR_GOOGLE_OAUTH_CLIENT, else <app>/config/google_oauth_client.json."""
    env = os.environ.get("PLANTAR_GOOGLE_OAUTH_CLIENT")
    if env:
        return env
    candidates = [os.path.join(app_dir(), "config", CLIENT_FILE)]
    if getattr(sys, "_MEIPASS", None):
        candidates.append(os.path.join(sys._MEIPASS, "config", CLIENT_FILE))
    for path in candidates:
        if os.path.isfile(path):
            return path
    return candidates[0]


def load_client_config(path=None):
    """{"installed": {...}} of the developer's Desktop-app OAuth client, or CloudNotConfigured."""
    path = path or client_config_path()
    if not os.path.isfile(path):
        raise CloudNotConfigured(
            "Google Drive is not set up in this copy of the app yet: the developer's OAuth client file is missing "
            f"({os.path.join('config', CLIENT_FILE)}). See GOOGLE_DRIVE_SETUP.md, part A.")
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise CloudNotConfigured(f"The OAuth client file cannot be read ({e}).") from None
    if "installed" not in data:
        kind = "a Web application" if "web" in data else "not a Desktop app"
        raise CloudNotConfigured(f"The OAuth client file is {kind} client. Create an OAuth client ID of type "
                                 "'Desktop app' (GOOGLE_DRIVE_SETUP.md, part A).")
    sec = dict(data["installed"])
    cid, secret = str(sec.get("client_id") or ""), str(sec.get("client_secret") or "")
    if not cid.endswith(".apps.googleusercontent.com") or not secret or "PASTE" in cid.upper():
        raise CloudNotConfigured("The OAuth client file still holds the example values - put the developer's "
                                 "Desktop-app client ID and secret in it (GOOGLE_DRIVE_SETUP.md, part A).")
    sec.setdefault("auth_uri", AUTH_URI)
    sec.setdefault("token_uri", TOKEN_URI)
    sec.setdefault("redirect_uris", ["http://localhost"])
    return {"installed": sec}


def libraries_present():
    try:
        import google.auth  # noqa: F401
        import google.oauth2.credentials  # noqa: F401
        import google_auth_oauthlib.flow  # noqa: F401
        import requests  # noqa: F401
        return True
    except ImportError:
        return False


def _need_libraries():
    if not libraries_present():
        raise CloudLibrariesMissing("Google Drive needs the packages google-auth and google-auth-oauthlib. "
                                    "Run Create Desktop Shortcut.bat again (it installs them), or "
                                    "python -m pip install -r requirements.txt")


def _read_json(path, default):
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, type(default)) else default
    except (OSError, ValueError):
        return default


def _write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


# ---- the per-user configuration (not secret)
CONFIG_DEFAULTS = {
    "link": "", "email": "", "folder_id": "", "folder_name": "", "folder_path": [], "drive_id": "",
    "resource_key": "", "auto_upload": True, "connection_status": "not connected", "connected_email": "",
    "saved_at": "",
}


def load_config():
    cfg = dict(CONFIG_DEFAULTS)
    cfg.update(_read_json(os.path.join(cloud_dir(), CONFIG_FILE), {}))
    if not isinstance(cfg.get("folder_path"), list):
        cfg["folder_path"] = []
    return cfg


def save_config(cfg):
    data = dict(CONFIG_DEFAULTS)
    data.update({k: v for k, v in dict(cfg).items() if k in CONFIG_DEFAULTS})
    data["saved_at"] = datetime.now().isoformat(timespec="seconds")
    _write_json(os.path.join(cloud_dir(), CONFIG_FILE), data)
    return data


def configured(cfg):
    """Everything an upload needs is in the configuration (connection checked separately)."""
    return bool(cfg.get("email") and cfg.get("folder_id"))


# =====================================================================================================
# small helpers
# =====================================================================================================
def extract_folder_id(value):
    """(folder id, resource key) from a Drive folder link or a bare id. 'root' for a My Drive link."""
    text = str(value or "").strip()
    if not text:
        raise ValueError("Paste the link of a Google Drive folder.")
    key = ""
    m = re.search(r"[?&]resourcekey=([A-Za-z0-9_-]+)", text)
    if m:
        key = m.group(1)
    for pattern in (r"/folders/([A-Za-z0-9_-]{10,})", r"[?&]id=([A-Za-z0-9_-]{10,})"):
        m = re.search(pattern, text)
        if m:
            return m.group(1), key
    if re.search(r"drive\.google\.com/drive/(u/\d+/)?(my-drive|home)\b", text):
        return "root", ""
    if re.search(r"/file/d/|docs\.google\.com/", text):
        raise ValueError("That is the link of a file, not of a folder. Open the folder in Google Drive and copy "
                         "its link (it contains /folders/).")
    if re.fullmatch(r"[A-Za-z0-9_-]{10,}", text):
        return text, ""
    raise ValueError("That does not look like a Google Drive folder link (it should contain /folders/).")


def valid_email(email):
    return bool(_EMAIL_RE.match(str(email or "").strip()))


def _canonical(email):
    local, _, domain = str(email or "").strip().casefold().partition("@")
    if domain in ("gmail.com", "googlemail.com"):          # Gmail ignores dots and +tags
        local = local.split("+", 1)[0].replace(".", "")
        domain = "gmail.com"
    return local + "@" + domain


def same_account(a, b):
    return bool(a and b) and _canonical(a) == _canonical(b)


def file_md5(path, chunk=1024 * 1024):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def norm(path):
    return os.path.normcase(os.path.abspath(path)) if path else ""


def _redact(text):
    """Never let something that looks like a token reach a message or a log line."""
    text = str(text or "")
    text = re.sub(r"ya29\.[0-9A-Za-z_\-\.]+", "ya29.<hidden>", text)
    text = re.sub(r"1//[0-9A-Za-z_\-]{10,}", "1//<hidden>", text)
    return re.sub(r"(?i)(access_token|refresh_token|code)=([^&\s]+)", r"\1=<hidden>", text)


class _RedactFilter(logging.Filter):
    def filter(self, record):
        try:
            record.msg = _redact(record.getMessage())
            record.args = ()
        except Exception:
            pass
        return True


def setup_log():
    """cloud_sync.log in the per-user folder (failed uploads are listed there). Safe to call again."""
    path = os.path.join(cloud_dir(), LOG_FILE)
    for h in list(log.handlers):
        if getattr(h, "_plantar_cloud", None) == path:
            return path
        if getattr(h, "_plantar_cloud", None):             # the per-user folder changed: follow it
            log.removeHandler(h)
            h.close()
    from logging.handlers import RotatingFileHandler
    try:
        handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    except OSError:
        return path
    handler._plantar_cloud = path
    handler.setFormatter(logging.Formatter("%(asctime)s  %(levelname)-7s %(message)s"))
    handler.addFilter(_RedactFilter())
    log.addHandler(handler)
    log.addFilter(_RedactFilter())
    log.setLevel(logging.INFO)
    return path


# =====================================================================================================
# token storage (per Windows user, encrypted with DPAPI)
# =====================================================================================================
_ENTROPY = b"PlantarPoseAnalysis/google-drive-token/v1"


def _dpapi(data, protect):
    import ctypes
    from ctypes import wintypes

    class BLOB(ctypes.Structure):
        _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_char))]

    def blob(raw):
        buf = ctypes.create_string_buffer(raw, len(raw))
        return BLOB(len(raw), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char))), buf

    crypt32, kernel32 = ctypes.windll.crypt32, ctypes.windll.kernel32
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    src, _keep1 = blob(data)
    ent, _keep2 = blob(_ENTROPY)
    out = BLOB()
    flags = 0x1                                            # CRYPTPROTECT_UI_FORBIDDEN
    if protect:
        fn = crypt32.CryptProtectData
        fn.argtypes = [ctypes.POINTER(BLOB), wintypes.LPCWSTR, ctypes.POINTER(BLOB), ctypes.c_void_p,
                       ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(BLOB)]
        ok = fn(ctypes.byref(src), "Plantar Pose Analysis - Google Drive", ctypes.byref(ent), None, None, flags,
                ctypes.byref(out))
    else:
        fn = crypt32.CryptUnprotectData
        fn.argtypes = [ctypes.POINTER(BLOB), ctypes.c_void_p, ctypes.POINTER(BLOB), ctypes.c_void_p,
                       ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(BLOB)]
        ok = fn(ctypes.byref(src), None, ctypes.byref(ent), None, None, flags, ctypes.byref(out))
    fn.restype = wintypes.BOOL
    if not ok:
        raise OSError(ctypes.get_last_error() or "DPAPI failed")
    try:
        return ctypes.string_at(out.pbData, out.cbData)
    finally:
        kernel32.LocalFree(ctypes.cast(out.pbData, ctypes.c_void_p))


class TokenStore:
    """The signed-in account's token. Windows: DPAPI-encrypted file (this Windows user only). Elsewhere (only
    for development): a JSON file readable by its owner only."""

    def __init__(self, folder=None):
        self.folder = folder or cloud_dir()
        self.windows = os.name == "nt"
        self.path = os.path.join(self.folder, TOKEN_FILE_WIN if self.windows else TOKEN_FILE_OTHER)

    def save(self, data):
        raw = json.dumps(data).encode("utf-8")
        tmp = self.path + ".tmp"
        if self.windows:
            try:
                raw = b"DPAPI1" + _dpapi(raw, True)
            except OSError as e:
                raise CloudAuthError(f"The Google token could not be stored securely (Windows DPAPI: {e}).") from None
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        os.replace(tmp, self.path)
        if not self.windows:
            os.chmod(self.path, 0o600)

    def load(self):
        try:
            with open(self.path, "rb") as f:
                raw = f.read()
        except OSError:
            return None
        try:
            if self.windows:
                if not raw.startswith(b"DPAPI1"):
                    return None
                raw = _dpapi(raw[6:], False)
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) and data.get("refresh_token") else None
        except (OSError, ValueError):
            log.warning("The stored Google token could not be read (another Windows user's file?) - "
                        "connect Google Drive again.")
            return None

    def clear(self):
        for p in (self.path, self.path + ".tmp"):
            try:
                os.remove(p)
            except OSError:
                pass


def stored_account(store=None):
    """The email the stored token belongs to ("" = none)."""
    data = (store or TokenStore()).load()
    return str(data.get("email") or "") if data else ""


def _credentials(token, client):
    from google.oauth2.credentials import Credentials
    sec = client["installed"]
    expiry = None
    if token.get("expiry"):
        try:
            expiry = datetime.fromisoformat(token["expiry"]).replace(tzinfo=None)
        except ValueError:
            expiry = None
    return Credentials(token=token.get("token"), refresh_token=token.get("refresh_token"),
                       token_uri=sec["token_uri"], client_id=sec["client_id"], client_secret=sec["client_secret"],
                       scopes=token.get("scopes") or SCOPES, expiry=expiry)


def _refresh_problem(exc):
    text = _redact(str(exc))
    if "invalid_grant" in text or "revoked" in text.lower() or "expired" in text.lower():
        return CloudReconnectNeeded("Google Drive access has expired or was revoked - press Connect Google Drive "
                                    "again (Settings -> Cloud Storage).")
    return CloudError(f"Google sign-in could not be refreshed: {text}", transient=True)


def open_drive(email=None, client=None, store=None, api=None, upload_api=None, resource_keys=None):
    """A DriveClient for the stored account. email: the account it must be (Settings)."""
    _need_libraries()
    client = client or load_client_config()
    store = store or TokenStore()
    token = store.load()
    if not token:
        raise CloudReconnectNeeded("Google Drive is not connected for this Windows user - Settings -> Cloud "
                                   "Storage -> Connect Google Drive.")
    if token.get("client_id") and token["client_id"] != client["installed"]["client_id"]:
        raise CloudReconnectNeeded("The app's Google OAuth client has changed - press Connect Google Drive again.")
    if email and not same_account(token.get("email"), email):
        raise CloudAccountMismatch(f"Google Drive is connected as {token.get('email')}, but Settings says {email}. "
                                   "Connect Google Drive again with the right account.")
    from google.auth.transport.requests import AuthorizedSession
    session = AuthorizedSession(_credentials(token, client))
    return DriveClient(session, api=api, upload_api=upload_api, resource_keys=resource_keys)


# =====================================================================================================
# sign-in (OAuth 2.0 for installed apps: browser + loopback redirect + PKCE)
# =====================================================================================================
_PAGE = ("<!doctype html><html><head><meta charset='utf-8'><title>Plantar Pose Analysis</title></head>"
         "<body style='font-family:Segoe UI,Arial,sans-serif;margin:60px auto;max-width:560px;color:#222'>"
         "<h2>{title}</h2><p>{text}</p></body></html>")


class _Catcher(http.server.BaseHTTPRequestHandler):
    """Receives Google's redirect on 127.0.0.1 (only the first answer that carries code / error counts)."""

    def do_GET(self):
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        answer = {k: v[0] for k, v in query.items() if v}
        if "code" not in answer and "error" not in answer:
            self.send_response(404)
            self.end_headers()
            return
        if self.server.result is None:
            self.server.result = answer
        ok = "code" in answer
        body = _PAGE.format(title="Google Drive connected" if ok else "Google sign-in not completed",
                            text=("Return to Plantar Pose Analysis - it checks the account and finishes the "
                                  "connection. You can close this tab." if ok else
                                  "Return to Plantar Pose Analysis and press Connect Google Drive to try again."))
        data = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *_args):            # the request line holds the authorization code: never log it
        return


def connect(email, open_browser=None, cancel=None, timeout=SIGN_IN_TIMEOUT_S, on_url=None, client=None,
            store=None, api=None):
    """Sign in with Google in the browser, check the account is `email`, keep its token (this Windows user).
    Returns {"email", "name"}. Blocks until the browser answers: call it on a worker thread."""
    _need_libraries()
    email = str(email or "").strip()
    if not valid_email(email):
        raise CloudAuthError("Enter the Google account email (step 2) before connecting.")
    client = client or load_client_config()
    store = store or TokenStore()
    os.environ.setdefault("OAUTHLIB_RELAX_TOKEN_SCOPE", "1")     # Google may add earlier grants: checked below
    from google_auth_oauthlib.flow import Flow

    server = http.server.HTTPServer(("127.0.0.1", 0), _Catcher)
    server.timeout = 0.4
    server.result = None
    try:
        port = server.server_address[1]
        flow = Flow.from_client_config(client, scopes=SCOPES, redirect_uri=f"http://127.0.0.1:{port}/")
        url, state = flow.authorization_url(access_type="offline", prompt="select_account consent",
                                            login_hint=email, include_granted_scopes="true")
        if on_url is not None:
            on_url(url)
        opener = open_browser
        if opener is None:
            import webbrowser
            opener = webbrowser.open
        if not opener(url):
            log.info("The browser did not confirm opening the sign-in page - the link is shown in Settings.")
        log.info("Google sign-in started for %s (waiting for the browser on 127.0.0.1:%d).", email, port)
        deadline = time.monotonic() + float(timeout)
        while server.result is None:
            if cancel is not None and cancel.is_set():
                raise CloudCancelled("Google sign-in was cancelled.")
            if time.monotonic() > deadline:
                raise CloudAuthError(f"No answer from the Google sign-in page within {int(timeout // 60)} "
                                     "minutes. Press Connect Google Drive to try again.")
            server.handle_request()
    finally:
        server.server_close()
    answer = server.result
    if answer.get("state") != state:
        raise CloudAuthError("The answer from Google did not belong to this sign-in (state mismatch). Try again.")
    if "error" in answer:
        reason = "access was denied" if answer["error"] == "access_denied" else answer["error"]
        raise CloudAuthError(f"Google sign-in was not completed: {reason}.")
    try:
        flow.fetch_token(code=answer["code"])
    except Exception as e:
        raise CloudAuthError(f"Google did not accept the sign-in: {_redact(e)}") from None
    creds = flow.credentials
    granted = (flow.oauth2session.token or {}).get("scope") or creds.scopes or []
    granted = " ".join(granted) if isinstance(granted, (list, tuple)) else str(granted)
    revoke_token = creds.refresh_token or creds.token
    if SCOPES[0] not in granted.split():
        _revoke(revoke_token, flow.oauth2session)
        raise CloudAuthError("Google Drive access was not granted. Connect again and allow \"" + SCOPE_TEXT
                             + "\" on Google's page.")
    if not creds.refresh_token:
        _revoke(revoke_token, flow.oauth2session)
        raise CloudAuthError("Google returned no refresh token. Connect again.")
    from google.auth.transport.requests import AuthorizedSession
    drive = DriveClient(AuthorizedSession(creds), api=api)
    user = drive.about().get("user") or {}
    actual = str(user.get("emailAddress") or "")
    if not same_account(actual, email):
        _revoke(revoke_token, flow.oauth2session)
        raise CloudAccountMismatch(f"You signed in as {actual or 'another account'}, but step 2 says {email}. "
                                   f"Connect again and choose {email} on Google's page - or change the email.")
    store.save({"token": creds.token, "refresh_token": creds.refresh_token,
                "expiry": creds.expiry.isoformat() if creds.expiry else "", "scopes": list(SCOPES),
                "email": actual, "name": str(user.get("displayName") or ""),
                "client_id": client["installed"]["client_id"],
                "connected_at": datetime.now().isoformat(timespec="seconds")})
    log.info("Google Drive connected as %s.", actual)
    return {"email": actual, "name": str(user.get("displayName") or "")}


def _revoke(token, session=None):
    if not token:
        return
    try:
        import requests
        (session or requests).post(REVOKE_URI, data={"token": token}, timeout=15,
                                   headers={"Content-Type": "application/x-www-form-urlencoded"})
    except Exception:
        pass


def disconnect(store=None):
    """Forget this Windows user's Google token (revoked at Google when it can be reached)."""
    store = store or TokenStore()
    token = store.load()
    if token:
        _revoke(token.get("refresh_token"))
    store.clear()
    log.info("Google Drive disconnected.")


# =====================================================================================================
# Drive REST v3
# =====================================================================================================
_RETRY_STATUS = (429, 500, 502, 503, 504)
_RATE_REASONS = ("rateLimitExceeded", "userRateLimitExceeded", "backendError")


class DriveClient:
    def __init__(self, session, api=None, upload_api=None, resource_keys=None, retries=5, sleep=time.sleep,
                 cancel=None):
        self.session = session
        self.api = (api or DRIVE_API).rstrip("/")
        self.upload_api = (upload_api or UPLOAD_API).rstrip("/")
        if upload_api is None and api:
            self.upload_api = self.api.replace("/drive/v3", "/upload/drive/v3")
        self.headers = {}
        if resource_keys:
            self.headers["X-Goog-Drive-Resource-Keys"] = ",".join(f"{k}/{v}" for k, v in resource_keys.items() if v)
        self.retries = int(retries)
        self.sleep = sleep
        self.cancel = cancel

    # ---- one request, with retries for what is temporary
    def request(self, method, url, params=None, json_body=None, data=None, headers=None, ok=(200,), retries=None):
        import requests
        from google.auth.exceptions import RefreshError, TransportError
        h = dict(self.headers)
        if headers:
            h.update(headers)
        retries = self.retries if retries is None else int(retries)
        delay = 1.0
        for attempt in range(retries + 1):
            if self.cancel is not None and self.cancel.is_set():
                raise CloudCancelled("Upload stopped.")
            try:
                resp = self.session.request(method, url, params=params, json=json_body, data=data, headers=h,
                                            timeout=(20, 180), allow_redirects=False)
            except RefreshError as e:
                raise _refresh_problem(e) from None
            except (requests.ConnectionError, requests.Timeout, TransportError) as e:
                if attempt >= retries:
                    raise DriveError(f"Google Drive cannot be reached ({type(e).__name__}). Check the internet "
                                     "connection.", transient=True) from None
                self.sleep(delay)
                delay = min(delay * 2, 30.0)
                continue
            if resp.status_code in ok or (resp.status_code == 308 and 308 in ok):
                return resp
            reason, message = _error_of(resp)
            retry = resp.status_code in _RETRY_STATUS or (resp.status_code == 403 and reason in _RATE_REASONS)
            if retry and attempt < retries:
                self.sleep(delay)
                delay = min(delay * 2, 30.0)
                continue
            raise _drive_error(resp.status_code, reason, message, retry)
        raise DriveError("Google Drive did not answer.", transient=True)

    def _json(self, method, path, params=None, body=None, ok=(200,)):
        p = {"supportsAllDrives": "true"}
        p.update(params or {})
        return self.request(method, self.api + path, params=p, json_body=body, ok=ok).json()

    # ---- metadata
    def about(self):
        return self._json("GET", "/about", {"fields": "user(emailAddress,displayName)"})

    def get(self, file_id, fields="id,name,mimeType,trashed,driveId,parents,capabilities(canAddChildren,"
                                  "canListChildren,canEdit)"):
        return self._json("GET", f"/files/{urllib.parse.quote(file_id)}", {"fields": fields})

    def list(self, q, fields, drive_id=None, order_by=None):
        params = {"q": q, "fields": f"nextPageToken,files({fields})", "pageSize": "1000",
                  "includeItemsFromAllDrives": "true", "spaces": "drive"}
        if drive_id:
            params.update(corpora="drive", driveId=drive_id)
        else:
            params["corpora"] = "user"
        if order_by:
            params["orderBy"] = order_by
        out, token = [], None
        while True:
            if token:
                params["pageToken"] = token
            page = self._json("GET", "/files", params)
            out.extend(page.get("files") or [])
            token = page.get("nextPageToken")
            if not token:
                return out

    def children(self, folder_id, drive_id=None, folders_only=False):
        q = f"'{_q(folder_id)}' in parents and trashed = false"
        if folders_only:
            q += f" and mimeType = '{FOLDER_MIME}'"
        return self.list(q, "id,name,mimeType,md5Checksum,size,createdTime,capabilities(canAddChildren)",
                         drive_id=drive_id, order_by="name")

    def create_folder(self, parent_id, name):
        return self._json("POST", "/files", {"fields": "id,name,mimeType,createdTime"},
                          {"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]})

    # ---- content
    def upload(self, local_path, name, parent_id=None, file_id=None, mime=None, progress=None):
        """Create (parent_id) or update (file_id) a file with the content of local_path."""
        size = os.path.getsize(local_path)
        mime = mime or mimetypes.guess_type(name)[0] or "application/octet-stream"
        meta = {"name": name}
        if file_id is None:
            meta["parents"] = [parent_id]
        method = "POST" if file_id is None else "PATCH"
        path = "/files" if file_id is None else f"/files/{urllib.parse.quote(file_id)}"
        params = {"supportsAllDrives": "true", "fields": "id,name,md5Checksum,size"}
        if size <= SIMPLE_UPLOAD_MAX:
            with open(local_path, "rb") as f:
                content = f.read()
            boundary = "plantar_" + secrets.token_hex(12)
            body = (f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
                    f"{json.dumps(meta)}\r\n--{boundary}\r\nContent-Type: {mime}\r\n\r\n").encode("utf-8")
            body += content + f"\r\n--{boundary}--\r\n".encode("ascii")
            params["uploadType"] = "multipart"
            resp = self.request(method, self.upload_api + path, params=params, data=body,
                                headers={"Content-Type": f"multipart/related; boundary={boundary}"}, ok=(200, 201))
            if progress:
                progress(size, size)
            return resp.json()
        # resumable: start a session, then send the file in chunks (a lost chunk is asked for again)
        params["uploadType"] = "resumable"
        start = self.request(method, self.upload_api + path, params=params, json_body=meta,
                             headers={"X-Upload-Content-Type": mime, "X-Upload-Content-Length": str(size)},
                             ok=(200, 201))
        session_url = start.headers.get("Location")
        if not session_url:
            raise DriveError("Google Drive did not open an upload session.", transient=True)
        offset, failures = 0, 0
        with open(local_path, "rb") as f:
            while offset < size:
                f.seek(offset)
                chunk = f.read(CHUNK)
                end = offset + len(chunk) - 1
                try:                                # no blind re-send: after a failure Drive is asked what it has
                    resp = self.request("PUT", session_url, data=chunk, ok=(200, 201, 308), retries=0,
                                        headers={"Content-Range": f"bytes {offset}-{end}/{size}"})
                except DriveError as e:
                    failures += 1
                    if not e.transient or failures > 8:
                        raise
                    self.sleep(min(2.0 ** failures, 30.0))
                    resp = self.request("PUT", session_url, data=b"", ok=(200, 201, 308),
                                        headers={"Content-Range": f"bytes */{size}"})
                if resp.status_code in (200, 201):
                    if progress:
                        progress(size, size)
                    return resp.json()
                rng = resp.headers.get("Range", "")
                m = re.match(r"bytes=0-(\d+)", rng)
                offset = int(m.group(1)) + 1 if m else 0
                if progress:
                    progress(offset, size)
        raise DriveError("The upload did not finish.", transient=True)


def _q(value):
    return str(value).replace("\\", "\\\\").replace("'", "\\'")


def _error_of(resp):
    try:
        err = resp.json().get("error") or {}
        reason = ((err.get("errors") or [{}])[0] or {}).get("reason") or err.get("status") or ""
        return str(reason), str(err.get("message") or resp.reason or "")
    except ValueError:
        return "", str(resp.reason or "")


def _drive_error(status, reason, message, transient):
    message = _redact(message)
    if status == 401:
        return CloudReconnectNeeded("Google Drive refused the stored sign-in - press Connect Google Drive again.")
    if status == 404:
        return DriveError("Google Drive says this folder or file does not exist for the signed-in account (it was "
                          "deleted, or the account has no access to it).", status, reason)
    if status == 403 and reason in ("insufficientPermissions", "insufficientFilePermissions",
                                    "ACCESS_TOKEN_SCOPE_INSUFFICIENT"):
        return DriveError("The signed-in account may not change this Drive folder (view-only access). Choose a "
                          "folder it can edit.", status, reason)
    if status == 403 and reason == "storageQuotaExceeded":
        return DriveError("The Google Drive storage of this account is full.", status, reason)
    return DriveError(f"Google Drive error {status}: {message or reason}", status, reason, transient=transient)


# =====================================================================================================
# folder browsing (Settings -> Cloud Storage -> Retrieve Folders)
# =====================================================================================================
def open_folder(drive, folder_id):
    """The folder as the signed-in account sees it: {id, name, drive_id, can_add}. DriveError when it cannot."""
    meta = drive.get(folder_id)
    if meta.get("trashed"):
        raise DriveError("This Drive folder is in the trash.")
    if meta.get("mimeType") != FOLDER_MIME:
        raise DriveError("The link points to a file, not to a folder.")
    caps = meta.get("capabilities") or {}
    return {"id": meta["id"], "name": "My Drive" if folder_id == "root" else (meta.get("name") or meta["id"]),
            "drive_id": meta.get("driveId") or "", "can_add": bool(caps.get("canAddChildren", True))}


def subfolders(drive, folder_id, drive_id=None):
    items = drive.children(folder_id, drive_id=drive_id or None, folders_only=True)
    return [{"id": it["id"], "name": it.get("name") or it["id"],
             "can_add": bool((it.get("capabilities") or {}).get("canAddChildren", True))} for it in items]


# =====================================================================================================
# sync state (per Windows user): what happened to each session, for the UI and Retry
# =====================================================================================================
class SyncState:
    def __init__(self, folder=None):
        self.path = os.path.join(folder or cloud_dir(), STATE_FILE)
        self._lock = threading.RLock()
        data = _read_json(self.path, {})
        self.sessions = data.get("sessions") if isinstance(data.get("sessions"), dict) else {}

    def _save(self):
        try:
            _write_json(self.path, {"sessions": self.sessions})
        except OSError:
            log.warning("The upload state could not be saved (%s).", self.path)

    def get(self, path):
        with self._lock:
            return dict(self.sessions.get(norm(path)) or {})

    def update(self, path, **fields):
        with self._lock:
            entry = dict(self.sessions.get(norm(path)) or {})
            entry["path"] = os.path.abspath(path)
            entry.update(fields)
            self.sessions[norm(path)] = entry
            self._save()
            return dict(entry)

    def with_status(self, *statuses):
        with self._lock:
            return [dict(v) for v in self.sessions.values() if v.get("status") in statuses]

    def manifest(self, path):
        with self._lock:
            return dict((self.sessions.get(norm(path)) or {}).get("files") or {})


# =====================================================================================================
# session -> Drive
# =====================================================================================================
def session_parts(session_dir, base_directory):
    """[patient, analysis folder, session] of a session of the data folder; CloudError for anything else."""
    session = os.path.realpath(os.path.abspath(session_dir))
    base = os.path.realpath(os.path.abspath(base_directory or ""))
    if not base_directory or not os.path.isdir(base):
        raise CloudError("The data folder is not set (Settings -> General).")
    try:
        rel = os.path.relpath(session, base)
    except ValueError:
        raise CloudError("This folder is not inside the data folder - it is not uploaded.") from None
    parts = [p for p in rel.replace("\\", "/").split("/") if p not in ("", ".")]
    if not parts or parts[0] == "..":
        raise CloudError("This folder is not inside the data folder - it is not uploaded.")
    if len(parts) == 4 and parts[1].lower() == "spot_marching_analysis" and parts[3].lower() == "postural":
        parts = parts[:3]                    # the Postural test of a Spot Marching session: upload the session
    if len(parts) != 3 or parts[1].lower() not in ANALYSIS_KIND:
        raise CloudError("Only a test session folder (patient / test / session) is uploaded, not " + "/".join(parts))
    return parts


def session_root(session_dir, base_directory):
    parts = session_parts(session_dir, base_directory)
    return os.path.join(os.path.abspath(base_directory), *parts)


def kind_of(parts):
    return ANALYSIS_KIND.get(parts[1].lower(), "")


def _skip_name(name):
    low = name.lower()
    return low in SKIP_NAMES or low.startswith("~$") or low.endswith(SKIP_SUFFIXES)


class _Folders:
    """Drive folders by name under a parent, listed once per sync; never two folders made of the same name."""

    def __init__(self, drive, drive_id):
        self.drive, self.drive_id = drive, drive_id or None
        self.listing = {}
        self.duplicates = []

    def entries(self, parent_id):
        if parent_id not in self.listing:
            by_name = {}
            for item in self.drive.children(parent_id, drive_id=self.drive_id):
                by_name.setdefault(item.get("name", ""), []).append(item)
            for items in by_name.values():
                items.sort(key=lambda it: (it.get("createdTime") or "", it.get("id") or ""))
            self.listing[parent_id] = by_name
        return self.listing[parent_id]

    def folder(self, parent_id, name):
        same = [it for it in self.entries(parent_id).get(name, []) if it.get("mimeType") == FOLDER_MIME]
        if same:
            if len(same) > 1:
                self.duplicates.append(name)
                log.warning("Drive holds %d folders named %r in one place - the oldest is used.", len(same), name)
            return same[0]["id"]
        made = self.drive.create_folder(parent_id, name)
        made.setdefault("mimeType", FOLDER_MIME)
        self.entries(parent_id).setdefault(name, []).append(made)
        self.listing[made["id"]] = {}
        return made["id"]

    def file(self, parent_id, name):
        same = [it for it in self.entries(parent_id).get(name, [])
                if not str(it.get("mimeType", "")).startswith(GOOGLE_APPS)]
        return same[0] if same else None


def sync_session(session_dir, base_directory, root_id, email=None, drive=None, drive_id=None, resource_key="",
                 exclude=None, cancel=None, progress=None, state=None, stable_s=STABLE_S, now=time.time):
    """Mirror ONE session folder into <root>/<patient>/<test>/<session>/. Returns a summary dict:
    uploaded / updated / skipped / waiting (files left for the next sync) / files / drive_path / bytes."""
    parts = session_parts(session_dir, base_directory)
    local_root = os.path.join(os.path.abspath(base_directory), *parts)
    if not os.path.isdir(local_root):
        raise CloudError(f"The session folder does not exist any more: {local_root}")
    if not root_id:
        raise CloudError("No Google Drive folder is chosen (Settings -> Cloud Storage, step 4).")
    if drive is None:
        drive = open_drive(email, resource_keys={root_id: resource_key} if resource_key else None)
    drive.cancel = cancel
    if email:                                       # the token must still belong to the configured account
        actual = str((drive.about().get("user") or {}).get("emailAddress") or "")
        if not same_account(actual, email):
            raise CloudAccountMismatch(f"Google Drive is connected as {actual}, not {email}.")
    root = open_folder(drive, root_id)
    if not root["can_add"]:
        raise DriveError(f"The signed-in account may only view the Drive folder \"{root['name']}\" - choose a "
                         "folder it can edit (Settings -> Cloud Storage).")
    drive_id = drive_id or root.get("drive_id") or None
    folders = _Folders(drive, drive_id)
    parent = root["id"]
    for name in parts:
        parent = folders.folder(parent, name)

    exclude = exclude or (lambda _rel: False)
    manifest = state.manifest(local_root) if state is not None else {}
    files = []
    for cur, dirs, names in os.walk(local_root):
        rel_dir = os.path.relpath(cur, local_root)
        rel_dir = "" if rel_dir == "." else rel_dir.replace("\\", "/")
        dirs[:] = sorted(d for d in dirs if not _skip_name(d) and not os.path.islink(os.path.join(cur, d))
                         and not exclude((rel_dir + "/" + d).lstrip("/") + "/"))
        for name in sorted(names):
            rel = (rel_dir + "/" + name).lstrip("/")
            full = os.path.join(cur, name)
            if _skip_name(name) or os.path.islink(full) or exclude(rel):
                continue
            files.append((rel, full))
    summary = {"uploaded": 0, "updated": 0, "skipped": 0, "waiting": 0, "files": len(files),
               "drive_path": "/".join([root["name"]] + parts), "bytes": 0, "duplicates": []}
    new_manifest = {}
    folder_ids = {"": parent}
    for i, (rel, full) in enumerate(files):
        if cancel is not None and cancel.is_set():
            raise CloudCancelled("Upload stopped.")
        try:
            st = os.stat(full)
        except OSError:
            continue                                # removed meanwhile
        if now() - st.st_mtime < stable_s:
            summary["waiting"] += 1                 # may still be being written: next sync
            continue
        rel_dir, _, name = rel.rpartition("/")
        if rel_dir not in folder_ids:
            pid = parent
            built = ""
            for piece in rel_dir.split("/"):
                built = (built + "/" + piece).lstrip("/")
                if built not in folder_ids:
                    folder_ids[built] = folders.folder(pid, piece)
                pid = folder_ids[built]
        pid = folder_ids[rel_dir]
        remote = folders.file(pid, name)
        known = manifest.get(rel) or {}
        if progress:
            progress(i, len(files), f"{rel}")
        if (remote and known.get("id") == remote.get("id") and known.get("size") == st.st_size
                and known.get("mtime") == st.st_mtime_ns and remote.get("md5Checksum") == known.get("md5")):
            summary["skipped"] += 1                 # unchanged since its last upload: no need to read it
            new_manifest[rel] = known
            continue
        md5 = file_md5(full)
        if remote and str(remote.get("size")) == str(st.st_size) and remote.get("md5Checksum") == md5:
            summary["skipped"] += 1
        elif remote:
            remote = drive.upload(full, name, file_id=remote["id"])
            summary["updated"] += 1
            summary["bytes"] += st.st_size
            log.info("updated  %s/%s", summary["drive_path"], rel)
        else:
            remote = drive.upload(full, name, parent_id=pid)
            folders.entries(pid).setdefault(name, []).append(remote)
            summary["uploaded"] += 1
            summary["bytes"] += st.st_size
            log.info("uploaded %s/%s", summary["drive_path"], rel)
        new_manifest[rel] = {"id": remote.get("id"), "size": st.st_size, "mtime": st.st_mtime_ns,
                             "md5": remote.get("md5Checksum") or md5}
    summary["duplicates"] = sorted(set(folders.duplicates))
    if state is not None:
        old = state.manifest(local_root)
        old.update(new_manifest)
        state.update(local_root, files=old)
    if progress:
        progress(len(files), len(files), "done")
    return summary
