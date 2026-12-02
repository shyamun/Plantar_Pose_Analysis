"""
ui/static_view.py

Static session in Data Retrieval.

    Pressure Heatmap | Maximum Pressure Variation
    COP and Combined CG | Static Information

As in the old tab, the raw heatmap is decoded ONCE into a per-pixel
pressure map (core.pressure, matplotlib jet), and both the hover read-out
and the Static Information table come from that one map, so they always
agree (the MAX and COP+CG images are annotated copies of the heatmap with
the same geometry, so hovering them reads the same map). The saved
pressure_results_Static.xlsx is only used if the heatmap can't be decoded.
v30: the hover also shows the raw ADC value of the sensor cell under the
pointer (snapshot_ADC_Static_*.csv).

All file reading / decoding happens on a worker thread.
"""

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QVBoxLayout, QWidget, QTabWidget

import app_settings
from core import pressure as P
from core import render as RND
from core import sessions as S
from ui import theme, workers
from ui.adc_readout import adc_line
from ui.static_info_tab import StaticInfoTab
from ui.widgets import (
    Card, EmptyState, ImageView, KeyValueTable, StatTile, hover_tip, label, load_qimage,
)


class SplitBar(QWidget):
    """Left / right load share bar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.left = self.right = None
        self.setFixedHeight(26)
        theme.manager().changed.connect(self.update)

    def set_split(self, left_pct, right_pct):
        self.left, self.right = left_pct, right_pct
        self.update()

    def paintEvent(self, e):
        m = theme.manager()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(m.t.track))
        p.drawRoundedRect(r, 7, 7)
        if self.left is not None and self.right is not None:
            total = max(self.left + self.right, 1e-9)
            lw = r.width() * self.left / total
            p.setBrush(QColor(m.accent))
            p.drawRoundedRect(QRectF(0, 0, lw, r.height()), 7, 7)
            p.setBrush(QColor(m.contrast))
            p.drawRoundedRect(QRectF(lw, 0, r.width() - lw, r.height()), 7, 7)
            p.setPen(QColor("#ffffff"))
            f = p.font()
            f.setPointSizeF(f.pointSizeF() - 0.5)
            f.setWeight(f.Weight.DemiBold)
            p.setFont(f)
            p.drawText(QRectF(10, 0, max(lw - 12, 0), r.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       f"L  {self.left:.1f} %")
            p.drawText(QRectF(lw, 0, r.width() - lw - 10, r.height()), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
                       f"{self.right:.1f} %  R")
        p.end()


class StaticView(QWidget):

    CELLS = (
        ("frame", "Pressure Heatmap", 0, 0),
        ("max", "Maximum Pressure Variation", 0, 1),
        ("cop_cg", "COP and Combined CG", 1, 0),
    )

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.path = None
        self.data = None
        self._token = 0

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(12)

        tiles = QHBoxLayout()
        tiles.setSpacing(12)
        self.tile_area = StatTile("Contact area", "cm²", "footprint")
        self.tile_avg = StatTile("Average pressure", "N/m²", "gauge")
        self.tile_max = StatTile("Peak pressure", "N/m²", "gauge")
        self.tile_cg = StatTile("CG offset from centre", "cm", "target")
        for t in (self.tile_area, self.tile_avg, self.tile_max, self.tile_cg):
            tiles.addWidget(t)
        outer.addLayout(tiles)

        self.grid_host = QWidget()
        grid = QGridLayout(self.grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(12)
        self.views = {}
        for key, title, r, c in self.CELLS:
            card = Card(title, padding=12, spacing=6)
            view = ImageView(placeholder="Loading…")
            view.setCursor(Qt.CursorShape.CrossCursor)
            view.hovered.connect(lambda fx, fy, gp, t=title, v=view: self._hover(v, t, fx, fy, gp))
            view.left.connect(lambda v=view: hover_tip(v).hide())
            card.add(view, 1)
            self.views[key] = view
            grid.addWidget(card, r, c)

        info = Card("Static Information", icon="list", padding=14, spacing=8)
        self.table = KeyValueTable()
        info.add(self.table)
        self.note = label("", "caption", wrap=True)
        info.add(self.note)
        info.body.addStretch(1)
        info.add(label("Load distribution  (image left / right half)", "overline"))
        self.split = SplitBar()
        info.add(self.split)
        grid.addWidget(info, 1, 1)
        for i in range(2):
            grid.setRowStretch(i, 1)
            grid.setColumnStretch(i, 1)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        overview = QWidget()
        ov = QVBoxLayout(overview)
        ov.setContentsMargins(0, 0, 0, 0)
        ov.addWidget(self.grid_host, 1)
        self.tabs.addTab(overview, "Overview")
        self.static_info = StaticInfoTab(self, postural=False)
        self.tabs.addTab(self.static_info, "Static Info")
        outer.addWidget(self.tabs, 1)

        self.missing = EmptyState("alert", "Static result files not found", "")
        self.missing.setVisible(False)
        outer.addWidget(self.missing, 1)

    # ------------------------------------------------------------
    def load(self, path, patient=None):
        self._token += 1
        token = self._token
        self.path = path
        self.data = None
        for v in self.views.values():
            v.set_image(None)
            v.set_placeholder("Loading…")
        self.table.set_rows([])
        self.note.setText("")
        self.split.set_split(None, None)
        for t in (self.tile_area, self.tile_avg, self.tile_max, self.tile_cg):
            t.set_value("–")

        files = S.find_static_files(path)
        missing = []
        if files["frame"] is None:
            missing.append("Heatmap image")
        if files["max"] is None:
            missing.append("MAX image")
        if files["cop_cg"] is None:
            missing.append("COP + CG image")
        if files["details"] is None:
            missing.append("pressure_results_Static.xlsx")
        if missing:
            self.tabs.setVisible(False)
            self.missing.setVisible(True)
            self.missing.set(text="Missing:\n" + "\n".join(missing) + f"\n\n{path}")
            self.page.static_loaded(None)
            return
        self.tabs.setVisible(True)
        self.missing.setVisible(False)

        def work():
            info = S.read_session_info(path)
            weight = S.static_weight_kg(files["details"], files["frame"], info)
            subject = S.static_subject(files["details"], files["frame"], info, fallback=patient)
            images = {k: load_qimage(files[k], 1600) for k, *_ in self.CELLS}
            maps = P.compute_pressure_maps(files["frame"], weight, colormap=P.snapshot_colormap(files["frame"]))
            stats = P.stats_from_pressure_maps(maps)
            split = P.left_right_split(maps)
            saved = S.read_static_details(files["details"]) if stats is None else None
            adc = RND.read_adc_csv(files["adc_csv"]) if files.get("adc_csv") else None     # raw 16 x 16 (hover)
            return dict(files=files, info=info, weight=weight, subject=subject, images=images,
                        maps=maps, stats=stats, split=split, saved=saved, adc=adc,
                        adc_threshold=RND.session_adc_threshold(path))

        def done(data):
            if token != self._token:
                return
            self.data = data
            self.static_info.load_static(self.path, data["files"], weight_kg=data["weight"], maps=data["maps"],
                                         adc=data["adc"], adc_threshold=data["adc_threshold"])
            for k, img in data["images"].items():
                self.views[k].set_image(img)
                if img is None:
                    self.views[k].set_placeholder("Image not found.")
            self._render_values()
            self.page.static_loaded(data)

        def failed(err):
            if token != self._token:
                return
            self.note.setText(f"Could not load this session:\n{err}")
            self.page.static_loaded(None)

        workers.run_task(work, on_done=done, on_error=failed, owner=self)

    # ------------------------------------------------------------
    def _render_values(self):
        d = self.data
        if d is None:
            return
        unit = app_settings.pressure_unit()
        ul = app_settings.pressure_unit_label(unit)
        stats = d["stats"]
        if stats is not None:
            stats = dict(stats, subject=d["subject"], weight_kg=d["weight"])
            source = stats
            self.note.setText("Computed from the heatmap – same values as the hover read-out.")
        else:
            source = d["saved"] or {}
            self.note.setText("Saved values – the heatmap could not be decoded.")

        def field(key):                       # 1.3: the N/m² rows come from the stored kPa values
            if key in P.N_M2_KEYS:
                return P.info_value({P.N_M2_KEYS[key]: S.lookup_field(source, P.N_M2_KEYS[key])}, key)
            return S.lookup_field(source, key)

        rows = [(key, text, P.format_value(field(key), P.info_decimals(key)))
                for text, key in P.visible_info_fields(unit)]
        self.table.set_rows(rows)

        def pressure(stat):
            key = P.stat_key(stat, unit)
            return P.format_pressure(P.pressure_in({key: S.lookup_field(source, key)}, stat, unit), unit)

        self.tile_area.set_value(P.format_value(S.lookup_field(source, "contact_area_cm2"), 1))
        self.tile_avg.set_value(pressure("avg"), ul)
        self.tile_max.set_value(pressure("max"), ul)
        self.tile_cg.set_value(P.format_value(S.lookup_field(source, "distance between cg and center point")))
        split = d.get("split")
        if split:
            self.split.set_split(split["left"]["share_pct"], split["right"]["share_pct"])

    def unit_changed(self):
        self._render_values()

    def _hover(self, view, title, fx, fy, gpos):
        maps = self.data["maps"] if self.data else None
        unit = app_settings.pressure_unit()
        ul = app_settings.pressure_unit_label(unit)
        head = f"<span style='color:#9fb0c8'>Static · {title}</span>"
        if maps is None:
            html = f"{head}<br>no pressure data{adc_line((self.data or {}).get('adc'), fx, fy)}"
        else:
            px = min(int(fx * maps["width"]), maps["width"] - 1)
            py = min(int(fy * maps["height"]), maps["height"] - 1)
            if maps["valid"][py, px]:
                reading = (f"<span style='font-size:12pt; font-weight:600'>"
                           f"{P.format_pressure(P.map_value(maps, unit, py, px), unit)} {ul}</span>")
            else:
                reading = f"<span style='font-size:12pt; font-weight:600'>0 {ul}</span> <span style='color:#9fb0c8'>(no contact)</span>"
            html = (f"{head}<br>{reading}{adc_line(self.data.get('adc'), fx, fy, self.data.get('adc_threshold'))}"
                    f"<br><span style='color:#9fb0c8'>at ({fx * maps['mat_width_cm']:.1f}, "
                    f"{fy * maps['mat_height_cm']:.1f}) cm on the mat</span>")
        hover_tip(view).show_text(gpos, html)

    def report_payload(self):
        if not self.data:
            return None
        d = self.data
        return {
            "kind": "static",
            "path": self.path,
            "files": d["files"],
            "info": d["info"],
            "subject": d["subject"],
            "weight_kg": d["weight"],
            "stats": d["stats"],
            "saved": d["saved"],
            "split": d["split"],
        }
