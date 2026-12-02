"""Precomputed Static-Info viewer used by both Static and Postural retrieval."""
import json, os
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QComboBox, QGridLayout, QHBoxLayout, QListView, QScrollArea, QSlider, QVBoxLayout, QWidget
from ui.widgets import Card, EmptyState, ImageView, KeyValueTable, WrapToolbar, hover_tip, label, load_qimage
from ui.adc_readout import RecordingADC, adc_line, frame_number, pending_line
from ui import theme, workers
import app_settings
from core import pressure as P


class _ReliableComboBox(QComboBox):
    """Stable toolbar combo whose popup remains a normal top-level Qt popup.

    Rebuilding the Static Info cards can cause focus churn; using an explicit
    QListView and restoring the current row before every popup prevents the
    dropdown from becoming visually empty/unresponsive after the first change.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setView(QListView())
        view = self.view()
        view.setMouseTracking(True)
        view.setVerticalScrollMode(QListView.ScrollMode.ScrollPerItem)
        view.setSelectionMode(QListView.SelectionMode.SingleSelection)
        view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMaxVisibleItems(12)

    def showPopup(self):
        view = self.view()
        idx = self.currentIndex()
        if idx >= 0 and self.model() is not None:
            view.setCurrentIndex(self.model().index(idx, self.modelColumn()))
        super().showPopup()
        view.raise_()
        view.activateWindow()



def _fmt(v):
    return "–" if v is None else f"{float(v):.2f}"


def _rows(d):
    if not d:
        return []
    unit = app_settings.pressure_unit()
    avg = P.format_pressure(P.pressure_in(d, "avg", unit), unit)          # 1.3: N/m², kPa or g/cm²
    mx = P.format_pressure(P.pressure_in(d, "max", unit), unit)
    ul = app_settings.pressure_unit_label(unit)
    return [
        ("area", "Contact Area (cm²)", _fmt(d.get("contact_area_cm2"))),
        ("force", "Total Force (N)", _fmt(d.get("total_force_N"))),
        ("avg", f"Average Pressure ({ul})", avg),
        ("max", f"Maximum Pressure ({ul})", mx),
        ("gx", "CG X from region centre (cm)", _fmt(d.get("cg variation(x direction)"))),
        ("gy", "CG Y from region centre (cm)", _fmt(d.get("cg variation (in y direction)"))),
        ("gd", "CG → Region Centre (cm)", _fmt(d.get("distance between cg and center point"))),
    ]


IMAGE_NAMES = {"frame": "Frame", "cop": "COP", "max": "MAX", "cop4q": "COP 4Q", "cop_cg": "COP + CG",
               "area_marked": "Area Marked"}


class StaticInfoTab(QWidget):
    """Viewer for precomputed region information; never calculates on retrieval.

    The images are interactive like the Mid-Frame Overview: hovering shows the pressure at that
    point, read from the raw frame of the same eye and frame (COP / MAX images are drawn on it)."""
    MODES = (("combined", "Combined"), ("individual", "Individual"),
             ("4_quadrant", "4 Quadrant"), ("6_quadrant", "6 Quadrant"))

    def __init__(self, parent=None, postural=False):
        super().__init__(parent)
        self.postural = postural
        self.files = None
        self.records = {"open": [], "closed": []}
        self.index = 0
        self.images = {}
        self._token = 0
        self.maps = {}                 # raw frame path -> pressure maps for the hover read-out (None = no data)
        self._pending_maps = set()
        self.adc = RecordingADC()      # v30: raw ADC matrices of the recorded frames (hover)
        self._static_adc = None        # v30: raw ADC matrix of a static snapshot (hover)
        self._static_adc_threshold = 0

        lay = QVBoxLayout(self); lay.setContentsMargins(0,0,0,0); lay.setSpacing(12)
        bar = WrapToolbar()
        if postural:
            bar.left_layout.addWidget(label("Frame", "secondary"))
            self.frame_slider = QSlider(Qt.Orientation.Horizontal)
            self.frame_slider.setMinimumWidth(180); self.frame_slider.valueChanged.connect(self._frame_changed)
            bar.left_layout.addWidget(self.frame_slider, 1)
            self.frame_label = label("0 / 0", "secondary"); bar.left_layout.addWidget(self.frame_label)
        else:
            self.frame_slider = None; self.frame_label = None
        bar.left_layout.addWidget(label("Image", "secondary"))
        self.image_combo = _ReliableComboBox(); self.image_combo.setMinimumWidth(150); self.image_combo.addItem("Frame", "frame"); self.image_combo.activated.connect(lambda _i: self._refresh_images())
        bar.left_layout.addWidget(self.image_combo)
        self.hover_hint = label("Hover an image to read the pressure and the ADC value at that point.", "caption")
        bar.left_layout.addWidget(label("Static Info", "secondary"))
        self.mode_combo = _ReliableComboBox(); self.mode_combo.setMinimumWidth(150)
        for key,text in self.MODES: self.mode_combo.addItem(text,key)
        self.mode_combo.activated.connect(lambda _i: self._render_tables())
        bar.left_layout.addWidget(self.mode_combo)
        bar.left_layout.addStretch(1)
        bar.right_layout.addWidget(self.hover_hint)
        lay.addWidget(bar)

        self.image_host = QWidget(); self.image_grid = QGridLayout(self.image_host)
        self.image_grid.setContentsMargins(0,0,0,0); self.image_grid.setSpacing(10)
        lay.addWidget(self.image_host, 1)
        self.info_host = QWidget(); self.info_grid = QGridLayout(self.info_host)
        self.info_grid.setContentsMargins(0,0,0,0); self.info_grid.setSpacing(10)
        self.info_scroll = QScrollArea(); self.info_scroll.setWidgetResizable(True); self.info_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.info_scroll.setWidget(self.info_host)
        lay.addWidget(self.info_scroll, 1)
        self.empty = EmptyState("info", "Static Info not available", "This session was created before precomputed Static Info was added.")
        self.empty.setVisible(False); lay.addWidget(self.empty,1)

    def load_static(self, path, file_map, weight_kg=None, maps=None, adc=None, adc_threshold=0):
        class _Static: pass
        obj=_Static(); obj.path=path; obj.static_info=file_map.get("static_info")
        obj.file_map=file_map; obj.weight_kg=weight_kg
        self.load(obj)
        self._static_adc, self._static_adc_threshold = adc, adc_threshold or 0
        if maps is not None and file_map.get("frame"):
            self._cache_maps(file_map["frame"], maps)       # already decoded by the Static view

    def load(self, files):
        self._token += 1; token=self._token; self.files=files
        self.records={"open":[],"closed":[]}; self.images={}; self.index=0
        self.maps={}; self._pending_maps=set()
        self._static_adc = None; self._static_adc_threshold = 0
        self.adc.set_session(getattr(files, "path", None) if self.postural else None)
        self.empty.setVisible(False); self.image_host.setVisible(True); self.info_scroll.setVisible(True)
        paths = {"open": files.static_info.get("open") if self.postural else None,
                 "closed": files.static_info.get("closed") if self.postural else None}
        if not self.postural:
            # StaticView passes a lightweight object/dict with static_info path and image map.
            paths={"open": getattr(files,"static_info",None)}
        weight = getattr(files, "weight_kg", None)
        def work():
            out={}
            for eye,path in paths.items():
                if not path or not os.path.isfile(path): out[eye]=[]; continue
                try:
                    with open(path,"r",encoding="utf-8") as f: payload=json.load(f)
                    if "records" in payload: out[eye]=payload.get("records",[])
                    else: out[eye]=[{"index":0,"frame":payload.get("source_frame"),"images":payload.get("images",{}),"info":payload.get("info")}]
                    # Files written before the region-force fix (version 1) store
                    # forces ~40 000x too large; rescale them to body weight.
                    if int(payload.get("version", 1) or 1) < P.STATIC_INFO_VERSION and weight:
                        for rec in out[eye]:
                            rec["info"] = P.correct_legacy_region_forces(rec.get("info"), weight)
                except Exception: out[eye]=[]
            return out
        def done(out):
            if token!=self._token:return
            self.records=out
            n=max([len(v) for v in out.values()] or [0])
            if self.postural:
                self.frame_slider.blockSignals(True); self.frame_slider.setRange(0,max(n-1,0)); self.frame_slider.setValue(min(n//2,max(n-1,0))); self.frame_slider.blockSignals(False)
                self.index=int(self.frame_slider.value())
                self.frame_label.setText(f"{self.index} / {max(n-1,0)}")
            if n==0:
                self.empty.setVisible(True); self.image_host.setVisible(False); self.info_scroll.setVisible(False); return
            self.info_scroll.setVisible(True)
            self._refresh_image_options(); self._refresh_images()
        workers.run_task(work,on_done=done,on_error=lambda e: self.empty.setVisible(True),owner=self)

    def _frame_changed(self,v):
        self.index=int(v); self.frame_label.setText(f"{self.index} / {max(len(self.records.get('open',[]))-1,len(self.records.get('closed',[]))-1,0)}"); self._refresh_images()

    def _record(self,eye):
        rows=self.records.get(eye,[])
        if not rows:return None
        for rec in rows:
            if int(rec.get("index", -1)) == int(self.index):
                return rec
        # Older/precomputed files may not carry an index; fall back safely.
        return rows[min(self.index, len(rows)-1)]

    def _refresh_image_options(self):
        available=[]
        recs=[self._record(e) for e in ("open","closed") if self._record(e)]
        for key,label_ in (("frame","Frame"),("cop","COP"),("max","MAX"),("cop4q","COP 4Q"),("cop_cg","COP + CG"),("area_marked","Area Marked")):
            if self.postural:
                ok = any(r and r.get("images",{}).get(key) for r in recs)
            else:
                fmap=getattr(self.files,"file_map",{})
                ok = bool(fmap.get(key))
            if ok: available.append((key,label_))
        previous = self.image_combo.currentData()
        self.image_combo.blockSignals(True); self.image_combo.clear()
        for k,t in available:self.image_combo.addItem(t,k)
        i = self.image_combo.findData(previous)
        if i < 0:
            i = self.image_combo.findData("frame")
        self.image_combo.setCurrentIndex(max(i,0)); self.image_combo.blockSignals(False)

    def _clear(self, grid):
        while grid.count():
            item=grid.takeAt(0); w=item.widget()
            if w: w.deleteLater()

    def _refresh_images(self,*_):
        self._clear(self.image_grid)
        key=self.image_combo.currentData() or "frame"
        eyes=("open","closed") if self.postural else ("open",)
        col=0
        for eye in eyes:
            rec=self._record(eye)
            if not rec: continue
            name=rec.get("images",{}).get(key) or rec.get("frame") if key=="frame" else rec.get("images",{}).get(key)
            if not name: continue
            base=self.files.path if self.postural else self.files.path
            # For postural image names live in their respective folders.
            if self.postural:
                folder=self.files.folders.get(("Frame" if key=="frame" else ("COP" if key=="cop" else "MAX" if key=="max" else "COP 4Q"),eye))
                if key=="cop_cg": folder=os.path.dirname(self.files.static_info.get(eye,""))
                path=os.path.join(folder,name) if folder else None
            else:
                fmap=getattr(self.files,"file_map",{})
                path=fmap.get(key) or (os.path.join(self.files.path,name) if name else None)
            card=Card("Eyes Open" if eye=="open" else "Eyes Closed", padding=8)
            view=ImageView(placeholder="Image not found.")
            if path and os.path.isfile(path): view.set_image(load_qimage(path,1400))
            else: view.set_placeholder("Image not found.")
            view.setCursor(Qt.CursorShape.CrossCursor)
            view.hovered.connect(lambda fx, fy, gp, e=eye, k=key, vv=view: self._hover(vv, e, k, fx, fy, gp))
            view.left.connect(lambda vv=view: hover_tip(vv).hide())
            card.add(view,1); self.image_grid.addWidget(card,0,col); col+=1
            raw = self._raw_frame_path(eye)
            if raw and raw not in self.maps:
                self._compute_maps(raw)          # ready before the pointer gets there
        self._render_tables()

    # ---------------- hover read-out (same as the Mid-Frame Overview)
    def _raw_frame_path(self, eye):
        """The raw heatmap frame the pressure is read from (COP / MAX / COP 4Q are drawn on it)."""
        if not self.postural:
            return (getattr(self.files, "file_map", None) or {}).get("frame")
        rec = self._record(eye)
        folders = getattr(self.files, "folders", None) or {}
        folder = folders.get(("Frame", eye))
        name = ((rec or {}).get("images") or {}).get("frame") or (rec or {}).get("frame")
        if not folder or not name:
            return None
        path = os.path.join(folder, name)
        return path if os.path.isfile(path) else None

    def _cache_maps(self, raw, maps):
        self.maps[raw] = maps
        while len(self.maps) > 8:
            self.maps.pop(next(iter(self.maps)))

    def _compute_maps(self, raw):
        if raw in self._pending_maps:
            return
        self._pending_maps.add(raw)
        weight = getattr(self.files, "weight_kg", None)
        colormap = "opencv" if self.postural else P.snapshot_colormap(raw)
        token = self._token

        def work():
            return P.compute_pressure_maps(raw, weight, colormap=colormap)

        def done(maps):
            self._pending_maps.discard(raw)
            if token == self._token:
                self._cache_maps(raw, maps)

        def failed(_e):
            self._pending_maps.discard(raw)

        workers.run_task(work, on_done=done, on_error=failed, owner=self)

    def _hover(self, view, eye, key, fx, fy, gpos):
        raw = self._raw_frame_path(eye)
        unit = app_settings.pressure_unit()
        ul = app_settings.pressure_unit_label(unit)
        where = ((("Eyes Open" if eye == "open" else "Eyes Closed") + " · ") if self.postural else "Static · ")
        where += IMAGE_NAMES.get(key, str(key)) + (f" · frame {self.index}" if self.postural else "")
        head = f"<span style='color:#9fb0c8'>{where}</span>"
        if raw is None:
            html = f"{head}<br>no pressure data"
        elif raw not in self.maps:
            self._compute_maps(raw)
            html = f"{head}<br>..."
        elif self.maps[raw] is None:
            html = f"{head}<br>no pressure data"
        else:
            maps = self.maps[raw]
            px = min(max(int(fx * maps["width"]), 0), maps["width"] - 1)
            py = min(max(int(fy * maps["height"]), 0), maps["height"] - 1)
            if maps["valid"][py, px]:
                reading = (f"<span style='font-size:12pt; font-weight:600'>"
                           f"{P.format_pressure(P.map_value(maps, unit, py, px), unit)} {ul}</span>")
            else:
                reading = (f"<span style='font-size:12pt; font-weight:600'>0 {ul}</span> "
                           f"<span style='color:#9fb0c8'>(no contact)</span>")
            html = (f"{head}<br>{reading}{self._adc_line(eye, raw, fx, fy)}<br><span style='color:#9fb0c8'>at "
                    f"({fx * maps['mat_width_cm']:.1f}, {fy * maps['mat_height_cm']:.1f}) cm on the mat</span>")
        hover_tip(view).show_text(gpos, html)

    def _adc_line(self, eye, raw, fx, fy):
        """Raw ADC of the sensor cell under the pointer (snapshot CSV, or the frame's matrix of the recording)."""
        if not self.postural:
            return adc_line(self._static_adc, fx, fy, self._static_adc_threshold)
        idx = frame_number(raw, self.index)
        matrix = self.adc.matrix(eye, idx, owner=self)
        if matrix is None:
            return pending_line() if self.adc.is_loading(eye) else ""
        return adc_line(matrix, fx, fy, self.adc.threshold)

    def _render_tables(self,*_):
        self._clear(self.info_grid)
        mode=self.mode_combo.currentData() or "combined"
        eyes=("open","closed") if self.postural else ("open",)
        col=0; row=0
        for eye in eyes:
            rec=self._record(eye)
            if not rec: continue
            data=rec.get("info",{}).get(mode,{})
            if mode=="combined": items=[("Combined",data)]
            else: items=list(data.items()) if isinstance(data,dict) else []
            for title,d in items:
                card=Card(f"{'Eyes Open · ' if eye=='open' and self.postural else 'Eyes Closed · ' if self.postural else ''}{title}",icon="list",padding=10)
                table=KeyValueTable(); table.set_rows(_rows(d)); card.add(table)
                self.info_grid.addWidget(card,row,col)
                col+=1
                if col>=2: col=0; row+=1
