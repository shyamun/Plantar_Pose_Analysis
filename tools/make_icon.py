"""Render assets/app.ico + assets/app.png from the app's logo drawing (run once)."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication(sys.argv)
from ui import icons, theme  # noqa: E402

theme.manager().apply("midnight", "Blue", True, notify=False)
out_png = os.path.join(HERE, "assets", "app.png")
pm = icons.logo_pixmap(256)
pm.setDevicePixelRatio(1.0)
pm.save(out_png)

from PIL import Image  # noqa: E402
img = Image.open(out_png).convert("RGBA")
img.save(os.path.join(HERE, "assets", "app.ico"),
         sizes=[(16, 16), (20, 20), (24, 24), (32, 32), (40, 40), (48, 48), (64, 64), (128, 128), (256, 256)])
print("wrote assets/app.png and assets/app.ico")
