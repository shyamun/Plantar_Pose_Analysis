"""
video_player.py

Small embeddable video player for Tk (OpenCV + Pillow), used by the
Postural "Videos" tab. Frames are read with cv2.VideoCapture and shown
on a Label; no extra video libraries needed.

    player = VideoPlayer(parent_frame, "video.mp4", image_store=dict_)
    player.play() / player.pause() / player.toggle()
    player.restart()          # back to frame 0
    player.is_playing         # bool
    player.ok                 # False if the file couldn't be opened

Each player has its own Play/Pause button and seek bar; several players
can also be driven together from outside (e.g. a "Play both" button),
each continuing from its own current seek position.
"""

import os
import platform
import subprocess
import tkinter as tk

import ttkbootstrap as tb

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False

try:
    from PIL import Image, ImageTk, ImageOps
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False


DISPLAY_MAX_SIZE = (960, 720)


def open_externally(path):
    """Open a file with the OS default application."""

    system = platform.system()

    if system == "Windows":
        os.startfile(path)  # noqa - Windows only
    elif system == "Darwin":
        subprocess.call(["open", path])
    else:
        subprocess.call(["xdg-open", path])


class VideoPlayer:

    def __init__(self, parent, video_path, image_store=None, on_state_change=None):
        """
        parent          - frame to build the player in (uses pack)
        video_path      - .mp4 path (None/missing shows a message)
        image_store     - dict to keep PhotoImage references alive
        on_state_change - called with no args whenever play/pause changes
        """

        self.parent = parent
        self.video_path = video_path
        self.images = image_store if image_store is not None else {}
        self.on_state_change = on_state_change

        self.ok = False
        self.is_playing = False
        self._seeking = False
        self._after_id = None
        self.cap = None

        if not video_path or not os.path.isfile(video_path):
            tb.Label(
                parent, text="Video file not found in this timestamp folder.", bootstyle="warning"
            ).pack(fill="both", expand=True, pady=20)
            return

        if not _CV2_AVAILABLE or not _PIL_AVAILABLE:
            self._fallback("opencv-python / Pillow is not installed.\n(pip install opencv-python pillow)")
            return

        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            self._fallback("Could not open video file.")
            return

        self.ok = True

        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        self.delay_ms = max(int(1000 / fps), 1) if fps > 0 else 40

        # controls are packed FIRST at the bottom so they always keep their
        # space; the video then fills whatever is left above them
        controls = tb.Frame(parent)
        controls.pack(side="bottom", fill="x", pady=(4, 0))

        self.video_label = tb.Label(parent, anchor="center")
        self.video_label.pack(side="top", fill="both", expand=True)

        self.play_btn = tb.Button(controls, text="\u25b6 Play", bootstyle="info", width=9,
                                  command=self.toggle)
        self.play_btn.pack(side="left", padx=4)

        self.seek_var = tk.DoubleVar(value=0)
        self.seek_scale = tb.Scale(
            controls, from_=0, to=max(self.frame_count - 1, 1),
            orient="horizontal", variable=self.seek_var
        )
        self.seek_scale.pack(side="left", fill="x", expand=True, padx=4)

        self.time_label = tb.Label(controls, text="", width=12, anchor="e", bootstyle="secondary")
        self.time_label.pack(side="left", padx=(4, 0))
        self._fps = fps

        self.seek_scale.bind("<ButtonPress-1>", self._on_seek_start)
        self.seek_scale.bind("<ButtonRelease-1>", self._on_seek_end)
        parent.bind("<Destroy>", self._on_destroy, add="+")

        self._key = f"video_frame_{id(self)}"
        self._resize_pending = False
        self.video_label.bind("<Configure>", self._on_label_resize, add="+")
        self._show_frame(0)

    # ---------------- public API ----------------

    def play(self):
        if not self.ok or self.is_playing:
            return

        # at the end? start over
        if self._position() >= self.frame_count - 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        self.is_playing = True
        self._sync_button()
        self._loop()

    def pause(self):
        if not self.ok:
            return

        self.is_playing = False
        if self._after_id is not None:
            try:
                self.parent.after_cancel(self._after_id)
            except Exception:
                pass
            self._after_id = None
        self._sync_button()

    def toggle(self):
        self.pause() if self.is_playing else self.play()

    def restart(self):
        if not self.ok:
            return
        was_playing = self.is_playing
        self.pause()
        self._show_frame(0)
        if was_playing:
            self.play()

    # ---------------- internals ----------------

    def _fallback(self, message):
        tb.Label(self.parent, text=message, bootstyle="warning", justify="center").pack(
            fill="both", expand=True, pady=10
        )
        tb.Button(
            self.parent, text="Open Externally", bootstyle="info",
            command=lambda: open_externally(self.video_path)
        ).pack(pady=5)

    def _position(self):
        try:
            return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
        except Exception:
            return 0

    def _show_frame(self, frame_pos=None):
        if frame_pos is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_pos)

        ret, frame = self.cap.read()
        if not ret:
            return False

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = ImageOps.contain(image, self._display_size(), method=Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)

        self.images[self._key] = photo
        self.video_label.configure(image=photo)

        pos = self._position()

        if not self._seeking:
            self.seek_var.set(pos)

        self.time_label.configure(
            text=f"{pos / self._fps:5.1f} / {self.frame_count / self._fps:.1f} s"
        )

        return True

    def _display_size(self):
        """Largest size that fits the space the video label actually has."""

        try:
            w = self.video_label.winfo_width()
            h = self.video_label.winfo_height()
        except Exception:
            w = h = 0

        if w < 50 or h < 50:          # not laid out yet
            return DISPLAY_MAX_SIZE

        return (min(w - 4, DISPLAY_MAX_SIZE[0]), min(h - 4, DISPLAY_MAX_SIZE[1]))

    def _on_label_resize(self, event=None):
        # re-fit the paused frame when the window/panel is resized
        if self.is_playing or self._resize_pending:
            return
        self._resize_pending = True

        def refit():
            self._resize_pending = False
            try:
                pos = max(self._position() - 1, 0)
                self._show_frame(pos)
            except Exception:
                pass

        self.parent.after(120, refit)

    def _loop(self):
        if not self.is_playing:
            return

        try:
            if not self.parent.winfo_exists():
                return
        except Exception:
            return

        if not self._show_frame():
            # reached the end
            self.is_playing = False
            self._after_id = None
            self._sync_button()
            return

        self._after_id = self.parent.after(self.delay_ms, self._loop)

    def _sync_button(self):
        try:
            self.play_btn.configure(text="\u23f8 Pause" if self.is_playing else "\u25b6 Play")
        except Exception:
            pass

        if self.on_state_change is not None:
            try:
                self.on_state_change()
            except Exception:
                pass

    def _on_seek_start(self, event):
        self._seeking = True

    def _on_seek_end(self, event):
        self._seeking = False
        self._show_frame(int(self.seek_var.get()))

    def _on_destroy(self, event=None):
        if event is not None and event.widget is not self.parent:
            return
        self.is_playing = False
        if self._after_id is not None:
            try:
                self.parent.after_cancel(self._after_id)
            except Exception:
                pass
        if self.cap is not None:
            self.cap.release()
