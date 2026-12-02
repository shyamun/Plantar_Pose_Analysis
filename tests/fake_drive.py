"""A small stand-in for the Google Drive v3 REST API and Google's OAuth token endpoint, for the tests of
core/cloud_storage.py. It runs on 127.0.0.1 in a thread and keeps everything in memory.

Implemented: about, files.get, files.list (the "'<id>' in parents and trashed = false [and mimeType = ...]"
queries the app sends, paged), files.create (folders), multipart and resumable uploads (create and update),
the OAuth token endpoint (authorization code with PKCE, refresh) and revoke. Every request must carry the
current access token. Failures can be injected (fail_uploads) and folders made view-only (readonly).
"""
import base64
import hashlib
import json
import re
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FOLDER = "application/vnd.google-apps.folder"


class FakeDrive:
    def __init__(self, email="tester@gmail.com", name="Tester"):
        self.email, self.name = email, name
        self.lock = threading.RLock()
        self.files = {}                     # id -> dict(id, name, mimeType, parents, content, createdTime, ...)
        self.n = 0
        self.tick = 0
        self.sessions = {}                  # resumable session id -> dict
        self.access_token = "ya29.fake-access-token-0001"
        self.refresh_token = "1//fake-refresh-token-abcdefghijklmnop"
        self.codes = {}                     # authorization code -> code_challenge
        self.revoked = []
        self.requests = []                  # (method, path) log
        self.fail_uploads = 0               # the next N upload requests answer 500
        self.fail_status = 500
        self.fail_chunk_at = None           # resumable: lose the connection once at this chunk offset
        self.readonly = set()               # folder ids the account may only view
        self.page_size = 2                  # small pages: the app must follow nextPageToken
        self.uploads = 0
        self.root = self._add("My Drive", FOLDER, [], fid="root-id")
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(self))
        self.port = self.httpd.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    # ---------------------------------------------------------------- data
    def _add(self, name, mime, parents, content=b"", fid=None):
        with self.lock:
            self.n += 1
            self.tick += 1
            fid = fid or f"id{self.n:04d}x{hashlib.md5(name.encode()).hexdigest()[:6]}"
            self.files[fid] = {"id": fid, "name": name, "mimeType": mime, "parents": list(parents),
                               "content": content, "trashed": False,
                               "createdTime": "2026-11-17T10:%02d:%02d.000Z" % divmod(self.tick, 60),
                               "revisions": 1}
            return self.files[fid]

    def folder(self, name, parent="root-id"):
        return self._add(name, FOLDER, [parent])["id"]

    def children(self, parent, name=None):
        with self.lock:
            return [f for f in self.files.values() if parent in f["parents"] and not f["trashed"]
                    and (name is None or f["name"] == name)]

    def path_ids(self, *names, parent="root-id"):
        """The id of the folder / file at names[...] under parent (None when missing; error when ambiguous)."""
        cur = parent
        for name in names:
            found = self.children(cur, name)
            if not found:
                return None
            assert len(found) == 1, f"{len(found)} items named {name!r}"
            cur = found[0]["id"]
        return cur

    def tree(self, parent="root-id", prefix=""):
        out = {}
        for f in sorted(self.children(parent), key=lambda f: f["name"]):
            if f["mimeType"] == FOLDER:
                out.update(self.tree(f["id"], prefix + f["name"] + "/"))
            else:
                out[prefix + f["name"]] = f["content"]
        return out

    def meta(self, f, fields=None):
        out = {k: f[k] for k in ("id", "name", "mimeType", "parents", "trashed", "createdTime")}
        if f["mimeType"] != FOLDER:
            out["size"] = str(len(f["content"]))
            out["md5Checksum"] = hashlib.md5(f["content"]).hexdigest()
        can_add = f["id"] not in self.readonly and not any(p in self.readonly for p in f["parents"])
        out["capabilities"] = {"canAddChildren": can_add, "canListChildren": True, "canEdit": can_add}
        return out

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def _handler(drive):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_a):
            pass

        def _send(self, status, body=None, headers=None):
            data = b"" if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
            self.send_response(status)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            if body is not None and not isinstance(body, bytes):
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _error(self, status, reason, message):
            self._send(status, {"error": {"code": status, "message": message, "errors": [{"reason": reason}]}})

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(n) if n else b""

        def _authorized(self):
            return self.headers.get("Authorization") == f"Bearer {drive.access_token}"

        def _route(self, method):
            url = urllib.parse.urlparse(self.path)
            q = {k: v[0] for k, v in urllib.parse.parse_qs(url.query).items()}
            body = self._body()
            drive.requests.append((method, url.path))
            if url.path == "/token" and method == "POST":
                return self._token(urllib.parse.parse_qs(body.decode()))
            if url.path == "/revoke" and method == "POST":
                drive.revoked.append(urllib.parse.parse_qs(body.decode()).get("token", [""])[0])
                return self._send(200, {})
            if not self._authorized():
                return self._error(401, "authError", "Invalid Credentials")
            if url.path == "/drive/v3/about":
                return self._send(200, {"user": {"emailAddress": drive.email, "displayName": drive.name}})
            m = re.fullmatch(r"/drive/v3/files/([^/]+)", url.path)
            if m and method == "GET":
                fid = "root-id" if m.group(1) == "root" else urllib.parse.unquote(m.group(1))
                f = drive.files.get(fid)
                if f is None or f.get("hidden"):
                    return self._error(404, "notFound", f"File not found: {fid}.")
                return self._send(200, drive.meta(f))
            if url.path == "/drive/v3/files" and method == "GET":
                return self._list(q)
            if url.path == "/drive/v3/files" and method == "POST":
                meta = json.loads(body or b"{}")
                parent = (meta.get("parents") or ["root-id"])[0]
                if parent in drive.readonly:
                    return self._error(403, "insufficientFilePermissions", "The user does not have sufficient "
                                                                            "permissions for this file.")
                return self._send(200, drive.meta(drive._add(meta["name"], meta.get("mimeType", ""), [parent])))
            if url.path.startswith("/upload/drive/v3/files"):
                return self._upload(method, url.path, q, body)
            if url.path.startswith("/upload/session/") and method == "PUT":
                return self._chunk(url.path.rsplit("/", 1)[1], body)
            return self._error(404, "notFound", "no such route")

        do_GET = lambda self: self._route("GET")          # noqa: E731
        do_POST = lambda self: self._route("POST")        # noqa: E731
        do_PATCH = lambda self: self._route("PATCH")      # noqa: E731
        do_PUT = lambda self: self._route("PUT")          # noqa: E731

        # ---------------------------------------------------------------- OAuth
        def _token(self, form):
            form = {k: v[0] for k, v in form.items()}
            if form.get("grant_type") == "authorization_code":
                challenge = drive.codes.pop(form.get("code"), None)
                verifier = form.get("code_verifier", "")
                calc = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
                if challenge is None or calc != challenge:
                    return self._send(400, {"error": "invalid_grant", "error_description": "bad code / PKCE"})
            elif form.get("grant_type") == "refresh_token":
                if form.get("refresh_token") != drive.refresh_token:
                    return self._send(400, {"error": "invalid_grant", "error_description": "Token has been expired"
                                                                                        " or revoked."})
            else:
                return self._send(400, {"error": "unsupported_grant_type"})
            return self._send(200, {"access_token": drive.access_token, "refresh_token": drive.refresh_token,
                                    "expires_in": 3599, "token_type": "Bearer",
                                    "scope": getattr(drive, "granted_scope", "https://www.googleapis.com/auth/drive")})

        # ---------------------------------------------------------------- files.list
        def _list(self, q):
            query = q.get("q", "")
            m = re.search(r"'([^']+)' in parents", query)
            parent = m.group(1) if m else None
            items = [f for f in drive.files.values() if not f.get("hidden")
                     and (parent is None or parent in f["parents"]) and not f["trashed"]]
            if "mimeType = '" + FOLDER + "'" in query:
                items = [f for f in items if f["mimeType"] == FOLDER]
            items.sort(key=lambda f: (f["name"], f["createdTime"]))
            start = int(q.get("pageToken") or 0)
            page = items[start:start + drive.page_size]
            out = {"files": [drive.meta(f) for f in page]}
            if start + drive.page_size < len(items):
                out["nextPageToken"] = str(start + drive.page_size)
            return self._send(200, out)

        # ---------------------------------------------------------------- uploads
        def _fail(self):
            if drive.fail_uploads > 0:
                drive.fail_uploads -= 1
                self._error(drive.fail_status, "backendError" if drive.fail_status >= 500 else "forbidden",
                            "injected failure")
                return True
            return False

        def _upload(self, method, path, q, body):
            if self._fail():
                return
            fid = path[len("/upload/drive/v3/files"):].strip("/") or None
            if q.get("uploadType") == "multipart":
                ctype = self.headers.get("Content-Type", "")
                boundary = ctype.split("boundary=", 1)[1]
                parts = body.split(b"--" + boundary.encode())
                meta = json.loads(parts[1].split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n", 1)[0])
                content = parts[2].split(b"\r\n\r\n", 1)[1][:-2]
                return self._store(fid, meta, content)
            if q.get("uploadType") == "resumable":
                meta = json.loads(body or b"{}")
                sid = f"s{len(drive.sessions) + 1}"
                drive.sessions[sid] = {"fid": fid, "meta": meta, "data": b"",
                                       "size": int(self.headers.get("X-Upload-Content-Length") or 0)}
                return self._send(200, {}, {"Location": f"{drive.base}/upload/session/{sid}"})
            return self._error(400, "badRequest", "uploadType")

        def _chunk(self, sid, body):
            sess = drive.sessions.get(sid)
            rng = self.headers.get("Content-Range", "")
            m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", rng)
            if m:
                start = int(m.group(1))
                if drive.fail_chunk_at is not None and start == drive.fail_chunk_at:
                    drive.fail_chunk_at = None
                    sess["data"] = sess["data"][:start] + body[: len(body) // 2]   # half arrived, then the line broke
                    return self._error(503, "backendError", "connection lost")
                if start != len(sess["data"]):
                    return self._error(400, "badRequest", f"expected offset {len(sess['data'])}, got {start}")
                sess["data"] += body
            if len(sess["data"]) >= sess["size"] and sess["size"]:
                return self._store(sess["fid"], sess["meta"], sess["data"])
            headers = {"Range": f"bytes=0-{len(sess['data']) - 1}"} if sess["data"] else {}
            return self._send(308, None, headers)

        def _store(self, fid, meta, content):
            drive.uploads += 1
            if fid:
                f = drive.files.get(fid)
                if f is None:
                    return self._error(404, "notFound", f"File not found: {fid}.")
                f["content"] = content
                f["revisions"] += 1
                return self._send(200, drive.meta(f))
            parent = (meta.get("parents") or ["root-id"])[0]
            if parent in drive.readonly:
                return self._error(403, "insufficientFilePermissions", "read only")
            f = drive._add(meta["name"], "application/octet-stream", [parent], content)
            return self._send(200, drive.meta(f))

    return H
