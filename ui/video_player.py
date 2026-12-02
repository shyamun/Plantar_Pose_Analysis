"""
ui/video_player.py

Embeddable video player (OpenCV decode -> QImage, drawn scaled by Qt),
used by the Postural "Videos" tab.

    player = VideoPlayer("video.mp4")
    player.play() / player.pause() / player.toggle() / player.restart()
    player.is_playing, player.ok
    player.stateChanged    (signal)

Each player has its own Play/Pause button and seek bar; several players
can also be driven together ("Play both" continues each one from its own
current seek position).
"""

import os

from PySide6.QtCore import QElapsedTimer, Qt, QTimer, Signal
from PySide6.QtWidgets import QHBoxLayout, QSlider, QVBoxLayout, QWidget

from ui import icons
from ui.widgets import EmptyState, ImageView, button, label, qimage_from_bgr

try:
    import cv2
    _CV2 = True
except ImportError:
    _CV2 = False


def open_externally(path):
    import platform
    import subprocess
    system = platform.system()
    if system == "Windows":
        os.startfile(path)  # noqa
    elif system == "Darwin":
        subprocess.call(["open", path])
    else:
        subprocess.call(["xdg-open", path])


class VideoPlayer(QWidget):

    stateChanged = Signal()

    def __init__(self, video_path, parent=None):
        super().__init__(parent)
        self.video_path = video_path
        self.ok = False
        self.is_playing = False
        self.cap = None
        self._seeking = False
        self._pos = 0

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        if not video_path or not os.path.isfile(video_path):
            lay.addWidget(EmptyState("video", "Video not found", "Video file not found in this timestamp folder."))
            return
        if not _CV2:
            lay.addWidget(EmptyState("alert", "OpenCV missing", "opencv-python is not installed."))
            return

        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            es = EmptyState("alert", "Could not open video", os.path.basename(video_path),
                            "Open externally", lambda: open_externally(video_path))
            lay.addWidget(es)
            return

        self.ok = True
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 25
        self.fps = fps if fps > 0 else 25.0
        self.frame_count = max(int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
        self.delay_ms = max(int(1000 / self.fps), 1)

        self.view = ImageView(radius=10)
        lay.addWidget(self.view, 1)

        controls = QHBoxLayout()
        controls.setSpacing(10)
        self.play_btn = button("", icon="play", variant="primary", icon_size=14)
        self.play_btn.setFixedSize(38, 34)
        self.play_btn.setToolTip("Play / Pause")
        self.play_btn.clicked.connect(self.toggle)
        controls.addWidget(self.play_btn)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, max(self.frame_count - 1, 1))
        self.slider.sliderPressed.connect(self._seek_start)
        self.slider.sliderReleased.connect(self._seek_end)
        self.slider.sliderMoved.connect(self._seek_preview)
        controls.addWidget(self.slider, 1)
        self.time_label = label("", "secondary")
        self.time_label.setMinimumWidth(92)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        controls.addWidget(self.time_label)
        lay.addLayout(controls)

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self._clock = QElapsedTimer()
        self._played_from = 0
        self._show_frame(0)

    # ---- public
    def play(self):
        if not self.ok or self.is_playing:
            return
        if self._pos >= self.frame_count:
            self._show_frame(0)
        self.is_playing = True
        self._played_from = self._pos
        self._clock.start()
        self.timer.start(max(5, self.delay_ms // 2))
        self._sync()

    def pause(self):
        if not self.ok:
            return
        self.is_playing = False
        self.timer.stop()
        self._sync()

    def toggle(self):
        self.pause() if self.is_playing else self.play()

    def restart(self):
        if not self.ok:
            return
        was = self.is_playing
        self.pause()
        self._show_frame(0)
        if was:
            self.play()

    def release(self):
        self.pause()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.ok = False

    # ---- internals
    def _sync(self):
        icons.bind(self.play_btn, "pause" if self.is_playing else "play", role="on-accent", size=14)
        self.stateChanged.emit()

    def _read(self, index=None):
        """Decode the next frame (or frame `index`) and show it. _pos = next frame to read."""
        if self.cap is None:
            return False
        if index is not None:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            self._pos = index
        ok, frame = self.cap.read()
        if not ok:
            return False
        self._pos += 1
        self.view.set_image(qimage_from_bgr(frame))
        return True

    def _show_frame(self, index):
        ok = self._read(index)
        self._update_labels()
        return ok

    def _update_labels(self):
        shown = max(self._pos - 1, 0)
        if not self._seeking:
            self.slider.blockSignals(True)
            self.slider.setValue(shown)
            self.slider.blockSignals(False)
        self.time_label.setText(f"{shown / self.fps:4.1f} / {self.frame_count / self.fps:.1f} s")

    def _tick(self):
        # real-time playback: skip frames if the GUI was briefly busy
        target = self._played_from + int(self._clock.elapsed() * self.fps / 1000.0)
        if target <= self._pos - 1:
            return
        if target >= self.frame_count:
            self.is_playing = False
            self.timer.stop()
            self._sync()
            return
        if target > self._pos:
            # small gaps: grab (no decode) the skipped frames
            for _ in range(min(target - self._pos, 8)):
                self.cap.grab()
                self._pos += 1
            if target > self._pos:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                self._pos = target
        if not self._read():
            self.is_playing = False
            self.timer.stop()
            self._sync()
            return
        self._update_labels()

    def _seek_start(self):
        self._seeking = True

    def _seek_preview(self, value):
        self.time_label.setText(f"{value / self.fps:4.1f} / {self.frame_count / self.fps:.1f} s")

    def _seek_end(self):
        self._seeking = False
        value = self.slider.value()
        was = self.is_playing
        self._show_frame(value)
        if was:
            self._played_from = self._pos
            self._clock.restart()

    def hideEvent(self, e):
        # leaving the tab pauses playback (saves CPU)
        if self.is_playing:
            self.pause()
        super().hideEvent(e)
