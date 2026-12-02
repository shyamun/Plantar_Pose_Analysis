"""
ui/cloud_settings.py - Settings -> Cloud Storage (Google Drive, direct connection with the user's own account).

The five steps, in this order:
    1  Google Drive folder link      pasted from Google Drive (the folder must be accessible to the account)
    2  Google account email          the account that signs in in step 3
    3  Connect Google Drive          Google's sign-in page opens in the default browser; the account that signs in
                                     must be the email of step 2; its token is kept for this Windows user only
    4  Retrieve folders              the linked folder is checked and its subfolders listed; open subfolders,
                                     go back up, and choose the destination ("Use this folder")
    5  Save configuration            email, link, chosen folder (id, name, path), connection status and the
                                     automatic-upload switch, kept for this Windows user (core/cloud_storage)
Below: the uploads - what is waiting / failed, Retry failed uploads, Upload all sessions now, the upload log.

Everything that talks to Google runs on a worker thread; the dialog never freezes. Nothing here is shown as
"connected" unless the stored token really belongs to the entered account.
"""
import os
import threading

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QVBoxLayout, QWidget,
)

from core import cloud_storage as CS
from ui import icons, theme, workers
from ui.widgets import Card, ToggleSwitch, button, label


def _step(number, title):
    lab = label(f"{number}   {title}", "h3")
    lab.setObjectName("StepTitle")
    return lab


class CloudStoragePanel(QWidget):
    def __init__(self, app, parent=None):
        super().__init__(parent)
        self.setObjectName("Transparent")
        self.app = app
        self.manager = getattr(app, "cloud", None)
        self.cfg = CS.load_config()
        self._busy = False
        self._cancel = None
        self._sign_in_url = ""
        self._crumbs = []                   # folders from the linked one down to the one listed
        self._selected = None
        if self.cfg.get("folder_id"):
            self._selected = {"id": self.cfg["folder_id"], "name": self.cfg.get("folder_name", ""),
                              "path": list(self.cfg.get("folder_path") or []), "drive_id": self.cfg.get("drive_id", ""),
                              "can_add": True}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)

        self.banner = Card("Google Drive is not available yet", icon="alert", padding=14, spacing=6)
        self.banner_text = label("", "secondary", wrap=True, selectable=True)
        self.banner.add(self.banner_text)
        lay.addWidget(self.banner)

        card = Card("Google Drive", icon="cloud", padding=16, spacing=8,
                    subtitle="Every finished test is also uploaded to your Google Drive - same folders as on this PC.")
        # 1 -------------------------------------------------------------------------------------------------
        card.add(_step(1, "Google Drive folder link"))
        self.link = QLineEdit(self.cfg.get("link", ""))
        self.link.setPlaceholderText("https://drive.google.com/drive/folders/…")
        self.link.textEdited.connect(self._link_edited)
        card.add(self.link)
        self.link_note = label("Open the folder in Google Drive, copy its link from the address bar (or Share → "
                               "Copy link) and paste it here. The account of step 2 must be able to open it.",
                               "caption", wrap=True)
        card.add(self.link_note)
        # 2 -------------------------------------------------------------------------------------------------
        card.add(_step(2, "Google account email"))
        self.email = QLineEdit(self.cfg.get("email", ""))
        self.email.setPlaceholderText("name@gmail.com")
        self.email.textEdited.connect(lambda _t: self._refresh())
        card.add(self.email)
        card.add(label("Your own Google account. The app never sees your password - Google's own page asks for it.",
                       "caption", wrap=True))
        # 3 -------------------------------------------------------------------------------------------------
        card.add(_step(3, "Connect Google Drive"))
        row = QHBoxLayout()
        row.setSpacing(8)
        self.connect_btn = button("  Connect Google Drive", icon="external", variant="primary", icon_size=15,
                                  tooltip="Opens Google's sign-in page in your browser")
        self.connect_btn.clicked.connect(self._connect)
        row.addWidget(self.connect_btn)
        self.cancel_btn = button("  Cancel", icon="x", icon_size=14)
        self.cancel_btn.clicked.connect(self._cancel_sign_in)
        row.addWidget(self.cancel_btn)
        self.copy_btn = button("  Copy sign-in link", icon="link", icon_size=14,
                               tooltip="If no browser page opened: paste this link into your browser")
        self.copy_btn.clicked.connect(self._copy_link)
        row.addWidget(self.copy_btn)
        self.disconnect_btn = button("  Disconnect", icon="log-out", variant="ghost", icon_size=14,
                                     tooltip="Forget this Windows user's Google sign-in (and revoke it at Google)")
        self.disconnect_btn.clicked.connect(self._disconnect)
        row.addWidget(self.disconnect_btn)
        row.addStretch(1)
        card.add_layout(row)
        self.conn_status = label("", "secondary", wrap=True)
        card.add(self.conn_status)
        card.add(label("Google asks for permission to see, edit, create and delete files in your Google Drive - the "
                       "smallest Drive permission that can open a folder you paste and add files to it. The app only "
                       "lists folders you open here and only adds files inside the folder you choose. The sign-in "
                       "is kept for this Windows user only, encrypted.", "caption", wrap=True))
        # 4 -------------------------------------------------------------------------------------------------
        card.add(_step(4, "Retrieve folders"))
        row = QHBoxLayout()
        row.setSpacing(8)
        self.retrieve_btn = button("  Retrieve Folders", icon="folder-open", icon_size=15,
                                   tooltip="Check the folder of step 1 and list its subfolders")
        self.retrieve_btn.clicked.connect(self._retrieve)
        row.addWidget(self.retrieve_btn)
        self.up_btn = button("  Up", icon="chevron-left", size="sm", icon_size=13)
        self.up_btn.clicked.connect(self._up)
        row.addWidget(self.up_btn)
        self.crumb = label("", "secondary")
        row.addWidget(self.crumb, 1)
        card.add_layout(row)
        self.folders = QListWidget()
        self.folders.setMinimumHeight(150)
        self.folders.itemDoubleClicked.connect(lambda item: self._open(item))
        self.folders.itemSelectionChanged.connect(self._refresh)
        card.add(self.folders)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.open_btn = button("  Open", icon="folder", size="sm", icon_size=13,
                               tooltip="Show the subfolders of the selected folder (or double-click it)")
        self.open_btn.clicked.connect(lambda: self._open(self.folders.currentItem()))
        row.addWidget(self.open_btn)
        self.use_btn = button("  Use this folder", icon="check", size="sm", variant="primary", icon_size=13,
                              tooltip="The selected folder - or, with none selected, the folder shown - becomes "
                                      "the destination")
        self.use_btn.clicked.connect(self._use)
        row.addWidget(self.use_btn)
        row.addStretch(1)
        card.add_layout(row)
        self.dest = label("", "secondary", wrap=True)
        card.add(self.dest)
        # 5 -------------------------------------------------------------------------------------------------
        card.add(_step(5, "Save configuration"))
        self.auto = ToggleSwitch("Upload every finished test automatically", bool(self.cfg.get("auto_upload", True)))
        self.auto.toggled.connect(lambda _on: self._refresh())
        card.add(self.auto)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.save_btn = button("  Save Configuration", icon="save", variant="primary", icon_size=15)
        self.save_btn.clicked.connect(lambda: self.save(show=True))
        row.addWidget(self.save_btn)
        self.saved_note = label("", "caption", wrap=True)
        row.addWidget(self.saved_note, 1)
        card.add_layout(row)
        lay.addWidget(card)

        # uploads ---------------------------------------------------------------------------------------------
        up = Card("Uploads", icon="cloud-upload", padding=16, spacing=8)
        self.up_status = label("", "secondary", wrap=True)
        up.add(self.up_status)
        self.failed_list = label("", "caption", wrap=True, selectable=True)
        up.add(self.failed_list)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.retry_btn = button("  Retry failed uploads", icon="refresh", icon_size=14)
        self.retry_btn.clicked.connect(lambda: self.manager and self.manager.retry_failed())
        row.addWidget(self.retry_btn)
        self.all_btn = button("  Upload all sessions now", icon="cloud-upload", icon_size=14,
                              tooltip="Every session of the data folder; files already on Drive are skipped")
        self.all_btn.clicked.connect(self._upload_all)
        row.addWidget(self.all_btn)
        self.log_btn = button("  Upload log", icon="file", icon_size=14, variant="ghost",
                              tooltip="cloud_sync.log - every upload and every failure")
        self.log_btn.clicked.connect(self._open_log)
        row.addWidget(self.log_btn)
        row.addStretch(1)
        up.add_layout(row)
        up.add(label("A test is always saved on this PC first; the upload follows in the background and never "
                     "slows a test down. A session is uploaded when nothing writes to it any more (after saving, "
                     "after processing, after its camera clips and pose results). Files already on Drive with the "
                     "same content are skipped; a changed file replaces the content of its Drive copy (Drive keeps "
                     "earlier versions for a while); nothing is ever deleted - here or on Drive.", "caption", wrap=True))
        lay.addWidget(up)
        lay.addStretch(1)

        if self.manager is not None:
            self.manager.changed.connect(self._refresh_uploads)
        self._refresh()
        self._refresh_uploads()

    # ================================================================================== state shown
    def _problem(self):
        if not CS.libraries_present():
            return ("The Google libraries are not installed. Run Create Desktop Shortcut.bat again (it installs "
                    "them) or: python -m pip install -r requirements.txt")
        try:
            CS.load_client_config()
        except CS.CloudError as e:
            return str(e) + "\n\nThis is a one-time step for whoever distributes the app, not for each user."
        return ""

    def _connected_as(self):
        account = self.manager.account if self.manager is not None else ""
        if not account and CS.libraries_present():
            try:
                account = CS.stored_account()
            except Exception:
                account = ""
        return account

    def _refresh(self):
        problem = self._problem()
        self.banner.setVisible(bool(problem))
        self.banner_text.setText(problem)
        email = self.email.text().strip()
        account = self._connected_as()
        connected = bool(account) and CS.same_account(account, email)
        busy = self._busy
        self.connect_btn.setEnabled(not busy and not problem)
        self.connect_btn.setText("  Connect again" if connected else "  Connect Google Drive")
        self.cancel_btn.setVisible(busy and self._cancel is not None)
        self.copy_btn.setVisible(busy and bool(self._sign_in_url))
        self.disconnect_btn.setVisible(bool(account) and not busy)
        if busy and self._cancel is not None:
            pass                                                  # text set by _connect
        elif connected:
            self.conn_status.setText(f"✓ Connected as {account}.")
        elif account:
            self.conn_status.setText(f"Signed in as {account}, which is not the email of step 2 - connect again "
                                     f"with {email or 'the right account'}, or correct the email.")
        else:
            self.conn_status.setText("Not connected.")
        can_list = connected and not busy
        self.retrieve_btn.setEnabled(can_list)
        self.up_btn.setVisible(len(self._crumbs) > 1)
        self.crumb.setText(" / ".join(c["name"] for c in self._crumbs))
        has_list = bool(self._crumbs)
        self.folders.setEnabled(has_list and not busy)
        self.open_btn.setEnabled(has_list and not busy and self.folders.currentItem() is not None)
        self.use_btn.setEnabled(has_list and not busy)
        if self._selected:
            path = " / ".join(self._selected.get("path") or [self._selected.get("name", "")])
            self.dest.setText(f"Destination: {path}" + ("" if self._selected.get("can_add", True) else
                                                        "  - view only, choose another folder"))
        else:
            self.dest.setText("Destination: not chosen yet - Retrieve Folders, then Use this folder.")
        self.save_btn.setEnabled(not busy)

    def _refresh_uploads(self):
        mgr = self.manager
        if mgr is None:
            self.up_status.setText("")
            return
        c = mgr.counts()
        parts = []
        if c["uploading"]:
            parts.append(f"uploading {mgr.running_label()}")
        if c["waiting"]:
            parts.append(f"{c['waiting']} waiting")
        if c["failed"]:
            parts.append(f"{c['failed']} failed")
        ready = mgr.ready()
        if not ready:
            head = "Uploads are off until steps 1-5 are done." if not mgr.cfg.get("folder_id") else \
                "Uploads wait until Google Drive is connected for this account."
        elif not mgr.cfg.get("auto_upload", True):
            head = "Automatic upload is off - Upload all sessions now uploads by hand."
        else:
            head = "Every finished test is uploaded automatically."
        self.up_status.setText(head + ("  ·  " + ", ".join(parts) if parts else "")
                               + (f"\n{mgr.last_message}" if mgr.last_message else ""))
        failed = mgr.state.with_status("failed")
        self.failed_list.setText("\n".join(f"✗ {mgr._label(e.get('path', ''))}: {e.get('error', '')}"
                                           for e in failed[:6]) + ("\n…" if len(failed) > 6 else ""))
        self.failed_list.setVisible(bool(failed))
        self.retry_btn.setEnabled(bool(failed))
        self.all_btn.setEnabled(ready)

    # ================================================================================== step 1
    def _link_edited(self, _text):
        try:
            fid, _key = CS.extract_folder_id(self.link.text())
            same = bool(self._crumbs) and self._crumbs[0]["id"] == fid
            self.link_note.setText("Folder link recognised." if fid else "")
        except ValueError as e:
            same = False
            self.link_note.setText(str(e) if self.link.text().strip() else "Paste the link of a Google Drive folder.")
        if not same:                       # another folder: the list and the choice belong to the old one
            self._crumbs = []
            self.folders.clear()
            if self._selected and self.cfg.get("link") != self.link.text().strip():
                self._selected = None
        self._refresh()

    # ================================================================================== step 3
    def _run(self, work, done, failed):
        """work() on a thread of its own (it may wait minutes for the browser); done / failed on the GUI thread."""
        def target():
            try:
                result = work()
            except Exception as e:                                  # CloudError: a message for the user
                workers.on_ui(failed, e)
                return
            workers.on_ui(done, result)

        threading.Thread(target=target, name="cloud-settings", daemon=True).start()

    def _connect(self):
        email = self.email.text().strip()
        if not CS.valid_email(email):
            QMessageBox.information(self, "Google Drive", "Enter the Google account email (step 2) first.")
            self.email.setFocus()
            return
        self._busy = True
        self._cancel = threading.Event()
        self._sign_in_url = ""
        self.conn_status.setText("Waiting for Google sign-in in your browser… Choose " + email +
                                 ", then allow access. (Cancel stops waiting.)")
        cancel = self._cancel

        def on_url(url):
            self._sign_in_url = url
            workers.on_ui(self._refresh)

        def work():
            return CS.connect(email, cancel=cancel, on_url=on_url)

        def done(info):
            self._busy, self._cancel = False, None
            if self.manager is not None:
                self.manager.reload()
            self._refresh()
            self.app.set_status(f"Google Drive connected as {info['email']}.", "success")
            if self.link.text().strip():
                self._retrieve()                                    # step 4 straight away

        def failed(e):
            self._busy, self._cancel = False, None
            if self.manager is not None:
                self.manager.reload(requeue=False)
            self._refresh()
            if not isinstance(e, CS.CloudCancelled):
                QMessageBox.warning(self, "Google Drive", str(e))
                self.conn_status.setText(f"Not connected: {e}")

        self._refresh()
        self._run(work, done, failed)

    def _cancel_sign_in(self):
        if self._cancel is not None:
            self._cancel.set()

    def _copy_link(self):
        if self._sign_in_url:
            QApplication.clipboard().setText(self._sign_in_url)
            self.app.set_status("Sign-in link copied - paste it into your browser.")

    def _disconnect(self):
        account = self._connected_as()
        if QMessageBox.question(self, "Disconnect Google Drive",
                                f"Forget the Google sign-in of {account or 'this account'} for this Windows user?\n\n"
                                "Uploads stop until you connect again. Nothing on Google Drive is deleted.") \
                != QMessageBox.StandardButton.Yes:
            return
        self._busy = True
        self._refresh()

        def done(_r):
            self._busy = False
            self._crumbs = []
            self.folders.clear()
            if self.manager is not None:
                self.manager.reload(requeue=False)
            cfg = CS.load_config()
            if cfg.get("email"):
                cfg["connection_status"], cfg["connected_email"] = "not connected", ""
                CS.save_config(cfg)
            self._refresh()
            self.app.set_status("Google Drive disconnected.", "success")

        def failed(e):
            self._busy = False
            self._refresh()
            QMessageBox.warning(self, "Google Drive", str(e))

        self._run(CS.disconnect, done, failed)

    # ================================================================================== step 4
    def _drive(self):
        fid, key = CS.extract_folder_id(self.link.text())
        return CS.open_drive(self.email.text().strip(), resource_keys={fid: key} if key else None), fid

    def _list(self, folder, push):
        def work():
            drive, _fid = self._drive()
            return CS.subfolders(drive, folder["id"], folder.get("drive_id"))

        def done(items):
            self._busy = False
            if push:
                self._crumbs.append(folder)
            self._fill(items)
            self._refresh()

        def failed(e):
            self._busy = False
            self._refresh()
            QMessageBox.warning(self, "Google Drive", str(e))

        self._busy = True
        self._refresh()
        self._run(work, done, failed)

    def _retrieve(self):
        try:
            CS.extract_folder_id(self.link.text())
        except ValueError as e:
            QMessageBox.information(self, "Google Drive", str(e))
            self.link.setFocus()
            return

        def work():
            drive, fid = self._drive()
            root = CS.open_folder(drive, fid)
            return root, CS.subfolders(drive, root["id"], root.get("drive_id"))

        def done(result):
            self._busy = False
            root, items = result
            self._crumbs = [root]
            self._fill(items)
            note = f"Linked folder: {root['name']} - {len(items)} subfolder{'s' if len(items) != 1 else ''}."
            if not root["can_add"]:
                note += " Your account may only view this folder: open a subfolder you can edit, or ask for edit access."
            self.link_note.setText(note)
            self._refresh()

        def failed(e):
            self._busy = False
            self._crumbs = []
            self.folders.clear()
            self._refresh()
            QMessageBox.warning(self, "Google Drive", f"The folder of step 1 cannot be opened with this account:\n\n{e}")

        self._busy = True
        self._refresh()
        self._run(work, done, failed)

    def _fill(self, items):
        self.folders.clear()
        color = theme.manager().t.text2
        for it in items:
            entry = QListWidgetItem(icons.get("folder", color, 16), it["name"] + ("" if it["can_add"] else "   (view only)"))
            entry.setData(Qt.ItemDataRole.UserRole, it)
            self.folders.addItem(entry)
        if not items:
            entry = QListWidgetItem("(no subfolders - Use this folder chooses the folder shown above)")
            entry.setFlags(Qt.ItemFlag.NoItemFlags)
            self.folders.addItem(entry)

    def _open(self, item):
        data = item.data(Qt.ItemDataRole.UserRole) if item is not None else None
        if not data or self._busy:
            return
        folder = dict(data)
        folder.setdefault("drive_id", self._crumbs[-1].get("drive_id", "") if self._crumbs else "")
        self._list(folder, push=True)

    def _up(self):
        if len(self._crumbs) > 1 and not self._busy:
            self._crumbs.pop()
            self._list(self._crumbs[-1], push=False)

    def _use(self):
        item = self.folders.currentItem()
        data = item.data(Qt.ItemDataRole.UserRole) if item is not None and item.isSelected() else None
        folder = dict(data) if data else dict(self._crumbs[-1]) if self._crumbs else None
        if folder is None:
            return
        if not folder.get("can_add", True):
            QMessageBox.information(self, "Google Drive", f"Your account may only view \"{folder['name']}\" - "
                                                          "choose a folder it can edit.")
            return
        path = [c["name"] for c in self._crumbs] + ([folder["name"]] if data else [])
        self._selected = {"id": folder["id"], "name": folder["name"], "path": path,
                          "drive_id": folder.get("drive_id") or (self._crumbs[0].get("drive_id", "") if self._crumbs
                                                                 else ""), "can_add": True}
        self.saved_note.setText("Not saved yet - press Save Configuration.")
        self._refresh()

    # ================================================================================== step 5
    def _values(self):
        link = self.link.text().strip()
        try:
            _fid, key = CS.extract_folder_id(link) if link else ("", "")
        except ValueError:
            key = ""
        email = self.email.text().strip()
        account = self._connected_as()
        connected = bool(account) and CS.same_account(account, email)
        sel = self._selected or {}
        return {"link": link, "email": email, "folder_id": sel.get("id", ""), "folder_name": sel.get("name", ""),
                "folder_path": list(sel.get("path") or []), "drive_id": sel.get("drive_id", ""),
                "resource_key": key, "auto_upload": self.auto.isChecked(),
                "connection_status": "connected" if connected else "not connected",
                "connected_email": account if connected else ""}

    def changed(self):
        saved = CS.load_config()
        return any(saved.get(k) != v for k, v in self._values().items())

    def save(self, show=False):
        """Step 5. Returns True when the configuration was saved."""
        values = self._values()
        problems = []
        if values["link"]:
            try:
                CS.extract_folder_id(values["link"])
            except ValueError as e:
                problems.append(str(e))
        if values["email"] and not CS.valid_email(values["email"]):
            problems.append("The email of step 2 is not an email address.")
        if problems:
            if show:
                QMessageBox.warning(self, "Google Drive", "\n".join(problems))
            return False
        self.cfg = CS.save_config(values)
        missing = []
        if not values["link"]:
            missing.append("the folder link (1)")
        if not values["email"]:
            missing.append("the email (2)")
        if values["connection_status"] != "connected":
            missing.append("the connection (3)")
        if not values["folder_id"]:
            missing.append("a destination folder (4)")
        self.saved_note.setText("✓ Saved." + (" Uploads start once these are done: " + ", ".join(missing) + "."
                                              if missing else " Finished tests are uploaded to "
                                              + " / ".join(values["folder_path"] or [values["folder_name"]]) + "."))
        if self.manager is not None:
            self.manager.reload()
        if show:
            self.app.set_status("Cloud Storage configuration saved.", "success")
        return True

    def commit(self):
        """The dialog's own Save: keep what was entered here too."""
        if self.changed():
            self.save(show=False)

    # ================================================================================== uploads
    def _upload_all(self):
        if self.manager is not None:
            if self.changed():
                self.save(show=False)
            self.manager.upload_all()

    def _open_log(self):
        path = os.path.join(CS.cloud_dir(), CS.LOG_FILE)
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(path if os.path.isfile(path) else CS.cloud_dir()))
