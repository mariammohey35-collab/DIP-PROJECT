"""Modern Tkinter interface for Medical Fake Detector.

Visual design system: ui_theme.py
Backend: src/ (unchanged). All existing actions, validations and outputs are
preserved; only the presentation and navigation have been redesigned.
"""
import re
import time
import tkinter as tk
from contextlib import contextmanager
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from src import detection, explanation as expl, feature_extraction, preprocessing
import ui_theme as ui

# ---------- Reused image helpers ----------
def histogram_image(gray):
    counts = np.bincount(gray.ravel(), minlength=256)
    heights = (counts / max(counts.max(), 1) * 250).astype(int)
    canvas = np.full((256, 256), 255, np.uint8)
    for x, h in enumerate(heights):
        canvas[256 - h:, x] = 40
    return canvas


def fit_image(array, size):
    """Aspect-preserving fit inside `size`: never crops or removes any pixels."""
    image = Image.fromarray(array).convert("RGB")
    w, h = image.size
    scale = min(size[0] / w, size[1] / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    image = image.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", size, (248, 250, 252))
    canvas.paste(image, ((size[0] - nw) // 2, (size[1] - nh) // 2))
    return ImageTk.PhotoImage(canvas)


SECTION_META = [
    ("Upload Image", "Upload Image", "Select a CT, MRI or X-ray scan", "upload"),
    ("Image Preprocessing", "Image Preprocessing",
     "Inspect each DIP stage side by side", "sliders"),
    ("Feature Extraction", "Feature Extraction",
     "Measured properties vs Dataset references", "table"),
    ("Image Analysis", "Image Analysis",
     "Euclidean distances behind the decision", "target"),
    ("Prediction Result", "Prediction Result",
     "REAL / FAKE verdict and reliability checks", "shield"),
    ("Suspicious Regions Visualization", "Suspicious Regions",
     "Original next to annotated copy", "heat"),
    ("Explanation of Results", "Explanation of Results",
     "Why this image was classified this way", "book"),
    ("Model Evaluation", "Model Evaluation",
     "Metrics on a separate held-out Test Set", "chart"),
]


class App:
    def __init__(self, root):
        self.root = root
        self.model = None
        self.gray = self.rgb = None
        self.stages = self.features = None
        self.colour = False
        self.path = None
        self.region_report = None
        self.explain_data = None
        self.predicted = None
        self.heatmap = tk.BooleanVar(value=False)
        self._busy_depth = 0
        self._actions = []
        self._active_nav = 1
        self._suppress_sync = False

        ui.configure_styles()
        root.title("Medical Fake Detector  |  DIP Analysis Suite")
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        w, h = min(1360, sw - 80), min(900, sh - 80)
        root.geometry(f"{w}x{h}+{max(0, (sw - w) // 2)}+{max(0, (sh - h) // 2)}")
        root.minsize(1100, 680)
        root.configure(bg=ui.BG)
        root.report_callback_exception = lambda kind, error, trace: (
            messagebox.showerror("Unexpected error", f"{kind.__name__}: {error}"),
            self.status_pill.set("Error", ui.DANGER_SOFT, ui.DANGER))

        self._build_sidebar()
        self._build_main()
        self._build_sections()
        self.select_nav(1, scroll=False)
        self._set_initial_text()

    # ---------- Shell ----------
    def _build_sidebar(self):
        side = tk.Frame(self.root, bg=ui.NAVY, width=236)
        side.pack(side="left", fill="y")
        side.pack_propagate(False)

        brand = tk.Frame(side, bg=ui.NAVY, padx=18, pady=20)
        brand.pack(fill="x")
        logo = tk.Canvas(brand, width=34, height=34, bg=ui.PRIMARY,
                         highlightthickness=0, bd=0)
        ui.round_rect(logo, 0, 0, 34, 34, 9, fill=ui.PRIMARY, outline="")
        logo.create_line(17, 8, 17, 26, fill="#FFFFFF", width=3, capstyle="round")
        logo.create_line(9, 17, 25, 17, fill="#FFFFFF", width=3, capstyle="round")
        logo.pack(side="left", padx=(0, 11))
        txt = tk.Frame(brand, bg=ui.NAVY)
        txt.pack(side="left")
        tk.Label(txt, text="Medical Fake", bg=ui.NAVY, fg="#FFFFFF",
                 font=ui.font(13, True)).pack(anchor="w")
        tk.Label(txt, text="Detector", bg=ui.NAVY, fg=ui.PRIMARY,
                 font=ui.font(13, True)).pack(anchor="w")
        tk.Label(side, text="DIP ANALYSIS SUITE", bg=ui.NAVY, fg=ui.FAINT,
                 font=ui.font(8, True)).pack(anchor="w", padx=20, pady=(0, 14))
        tk.Frame(side, bg=ui.NAVY_SOFT, height=1).pack(fill="x")

        tk.Label(side, text="WORKFLOW", bg=ui.NAVY, fg=ui.FAINT,
                 font=ui.font(8, True)).pack(anchor="w", padx=20, pady=(16, 8))
        self.nav_items = []
        for i, (_, nav_title, _, icon) in enumerate(SECTION_META, 1):
            item = ui.NavItem(side, i, nav_title, icon,
                              lambda n=i: self.select_nav(n))
            item.pack(fill="x")
            self.nav_items.append(item)

        foot = tk.Frame(side, bg=ui.NAVY_SOFT, padx=16, pady=14)
        foot.pack(side="bottom", fill="x")
        self.model_status = tk.Label(foot, text="Reference model: Not trained",
                                     bg=ui.NAVY_SOFT, fg=ui.NAVY_TEXT,
                                     font=ui.font(9))
        self.model_status.pack(anchor="w")
        tk.Label(foot, text="Academic prototype  •  Not for medical diagnosis",
                 bg=ui.NAVY_SOFT, fg=ui.FAINT, font=ui.font(8),
                 wraplength=195, justify="left").pack(anchor="w", pady=(8, 0))

    def _build_main(self):
        main = tk.Frame(self.root, bg=ui.BG)
        main.pack(side="right", fill="both", expand=True)

        # Top bar
        header = tk.Frame(main, bg=ui.CARD, height=76)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Frame(header, bg=ui.BORDER, height=1).pack(side="bottom", fill="x")
        left = tk.Frame(header, bg=ui.CARD, padx=24)
        left.pack(side="left", fill="y")
        self.header_title = tk.Label(left, text="Upload Image", bg=ui.CARD,
                                     fg=ui.TEXT, font=ui.font(15, True))
        self.header_title.pack(anchor="w", pady=(16, 0))
        self.header_sub = tk.Label(left, text="Select a CT, MRI or X-ray scan",
                                   bg=ui.CARD, fg=ui.MUTED, font=ui.font(9))
        self.header_sub.pack(anchor="w", pady=(2, 0))

        right = tk.Frame(header, bg=ui.CARD, padx=24)
        right.pack(side="right", fill="y")
        self.status_pill = ui.Pill(right, "No image", ui.SUBTLE, ui.MUTED)
        self.status_pill.pack(side="left", padx=(0, 14))
        self.actions = tk.Frame(right, bg=ui.CARD)
        self.actions.pack(side="left")
        for text, cmd, variant, icon in [
            ("Upload Image", self.upload, "secondary", "folder"),
            ("Analyze Image", self.analyze, "primary", "play"),
            ("Train & Evaluate", self.evaluate, "secondary", "chart"),
        ]:
            btn = ui.ActionButton(self.actions, text, cmd, variant=variant,
                                  icon=icon, padx=13, pady=7, size=9)
            btn.pack(side="left", padx=4)
            self._actions.append(btn)
        self.progress = ttk.Progressbar(right, style="App.Horizontal.TProgressbar",
                                        mode="indeterminate", length=100)

        # Scrollable workspace
        self.canvas = tk.Canvas(main, bg=ui.BG, highlightthickness=0, bd=0)
        scroll = ttk.Scrollbar(main, orient="vertical", command=self.canvas.yview)
        scroll.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.work = tk.Frame(self.canvas, bg=ui.BG, padx=24, pady=18)
        self._work_id = self.canvas.create_window((0, 0), window=self.work,
                                                  anchor="nw", tags=("work",))
        self.work.bind("<Configure>", lambda e: self.canvas.configure(
            scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", self._on_canvas_resize)
        self.canvas.configure(yscrollcommand=lambda a, b: (
            scroll.set(a, b), self._sync_nav() if not self._suppress_sync else None))
        self.canvas.bind_all("<MouseWheel>", self._on_wheel)
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-1, "units"))
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(1, "units"))

    def _on_canvas_resize(self, event):
        width = max(600, event.width - 48)
        self.canvas.itemconfigure(self._work_id, width=width)

    def _on_wheel(self, event):
        if isinstance(event.widget, (tk.Text, ttk.Treeview)):
            return
        self.canvas.yview_scroll(-1 * (event.delta // 120), "units")

    def _sync_nav(self):
        """Keep sidebar highlight aligned with the section nearest the top."""
        try:
            top = self.canvas.yview()[0] * self.work.winfo_reqheight()
        except Exception:
            return
        best, best_dist = 1, 10 ** 9
        for i, sec in enumerate(self.sections, 1):
            dist = abs(sec.winfo_y() - top)
            if dist < best_dist:
                best, best_dist = i, dist
        if best != self._active_nav:
            self._highlight_nav(best)
            self._set_header(best)

    def _set_header(self, number):
        title, _, subtitle, _ = SECTION_META[number - 1]
        self.header_title.configure(text=title)
        self.header_sub.configure(text=subtitle)

    def select_nav(self, number, scroll=True):
        self._highlight_nav(number)
        self._set_header(number)
        if scroll:
            self._suppress_sync = True
            try:
                self.work.update_idletasks()
                total = max(self.work.winfo_reqheight(), 1)
                y = max(0, (self.sections[number - 1].winfo_y() - 18) / total)
                self.canvas.yview_moveto(min(y, 1.0))
                self.root.update_idletasks()
            finally:
                self._suppress_sync = False

    def _highlight_nav(self, number):
        self._active_nav = number
        for i, item in enumerate(self.nav_items, 1):
            item.set_active(i == number)

    # ---------- Shared UI helpers ----------
    @contextmanager
    def busy(self, message):
        """Loading indicator: progress bar, status pill, cursor and disabled CTAs."""
        self._busy_depth += 1
        if self._busy_depth == 1:
            for btn in self._actions:
                btn.set_enabled(False)
            self.progress.pack(side="left", padx=(0, 14), before=self.status_pill)
            self.progress.start(12)
            self.status_pill.set(message, ui.INFO_SOFT, ui.INFO)
            self.root.configure(cursor="watch")
            self.root.update()
        try:
            yield
        finally:
            self._busy_depth -= 1
            if self._busy_depth == 0:
                self.progress.stop()
                self.progress.pack_forget()
                self.root.configure(cursor="")
                for btn in self._actions:
                    btn.set_enabled(True)
                self._refresh_status()

    def _refresh_status(self):
        if self.model is None:
            self.status_pill.set("No image" if self.gray is None else "Ready to analyze",
                                 ui.SUBTLE, ui.MUTED)
            self.model_status.configure(text="Reference model: Not trained")
        else:
            self.model_status.configure(text="Reference model: Ready")
            if self.gray is None:
                self.status_pill.set("Reference ready", ui.INFO_SOFT, ui.INFO)
            elif self.predicted is None:
                self.status_pill.set("Ready to analyze", ui.INFO_SOFT, ui.INFO)
            else:
                col = (ui.SUCCESS_SOFT, ui.SUCCESS) if self.predicted == "REAL" else (
                    ui.DANGER_SOFT, ui.DANGER)
                self.status_pill.set(self.predicted, *col)

    def textbox(self, parent, height, wrap="word"):
        box = tk.Frame(parent, bg=ui.SUBTLE, highlightbackground=ui.BORDER,
                       highlightthickness=1)
        box.pack(fill="x")
        scroll = ttk.Scrollbar(box)
        scroll.pack(side="right", fill="y")
        text = tk.Text(box, height=height, yscrollcommand=scroll.set,
                       bg=ui.SUBTLE, fg=ui.TEXT, font=ui.font(9, mono=True),
                       relief="flat", wrap=wrap, padx=10, pady=8)
        text.pack(side="left", fill="both", expand=True)
        scroll.configure(command=text.yview)
        return text

    def write(self, widget, text):
        widget.delete("1.0", "end")
        widget.insert("end", text)

    def show(self, view, array, size):
        photo = fit_image(array, size)
        view.configure(image=photo, text="")
        view.image = photo

    def image_tile(self, parent, title, size, badge=None):
        tile = tk.Frame(parent, bg=ui.SUBTLE, highlightbackground=ui.BORDER,
                        highlightthickness=1)
        tile.pack(side="left", expand=True, padx=(0, 12))
        head = tk.Frame(tile, bg=ui.SUBTLE, padx=10, pady=8)
        head.pack(fill="x")
        tk.Label(head, text=title, bg=ui.SUBTLE, fg=ui.TEXT,
                 font=ui.font(9, True)).pack(side="left")
        if badge:
            ui.Pill(head, badge, ui.CARD, ui.MUTED).pack(side="right")
        holder = tk.Frame(tile, bg=ui.SUBTLE, width=size[0], height=size[1])
        holder.pack(padx=8, pady=(0, 8))
        holder.pack_propagate(False)
        view = tk.Label(holder, bg=ui.SUBTLE, fg=ui.FAINT, text="No image",
                        font=ui.font(9))
        view.pack(expand=True)
        return view

    # ---------- Sections ----------
    def _build_sections(self):
        self.sections = []

        # 1. Upload Image
        c = ui.Card(self.work)
        c.pack(fill="x", pady=(0, 16))
        c.header(1, "Upload Image", "PNG, JPG, BMP or TIFF  •  CT, MRI or X-ray scans")
        body = c.content()
        row = tk.Frame(body, bg=ui.CARD)
        row.pack(fill="x")
        self.upload_btn = ui.ActionButton(row, "Choose Image", self.upload,
                                          variant="primary", icon="upload")
        self.upload_btn.pack(side="left")
        self.upload_status = tk.Label(row, text="No image loaded", bg=ui.CARD,
                                      fg=ui.MUTED, font=ui.font(10))
        self.upload_status.pack(side="left", padx=16)
        self.upload_alert = ui.Alert(body, "Upload a scan to begin the DIP workflow.",
                                     "info")
        self.upload_alert.pack(fill="x", pady=(12, 0))
        self.sections.append(c)

        # 2. Image Preprocessing
        c = ui.Card(self.work)
        c.pack(fill="x", pady=(0, 16))
        c.header(2, "Image Preprocessing",
                 "The original scan is never cropped or modified; stages are for inspection")
        body = c.content()
        pair = tk.Frame(body, bg=ui.CARD)
        pair.pack(fill="x")
        self.views = [
            self.image_tile(pair, "Original image (unchanged)", (285, 285), "ORIGINAL"),
            self.image_tile(pair, "Processed stage", (285, 285), "DIP STAGE"),
        ]
        stage_row = tk.Frame(body, bg=ui.CARD, pady=12)
        stage_row.pack(fill="x")
        tk.Label(stage_row, text="Processing stage", bg=ui.CARD, fg=ui.MUTED,
                 font=ui.font(9, True)).pack(side="left", padx=(0, 10))
        self.stage = ttk.Combobox(stage_row, state="readonly", width=34,
                                  style="App.TCombobox")
        self.stage.pack(side="left")
        self.stage.bind("<<ComboboxSelected>>", lambda e: self.show_stage())
        self.sections.append(c)

        # 3. Feature Extraction
        c = ui.Card(self.work)
        c.pack(fill="x", pady=(0, 16))
        c.header(3, "Feature Extraction",
                 "10 classical DIP measurements compared to Dataset reference averages")
        body = c.content()
        self.feature_table = ui.DataTable(
            body, ("feature", "value", "real_ref", "fake_ref", "contribution"),
            ("Feature", "Your image", "REAL ref", "FAKE ref", "d(REAL) - d(FAKE)"),
            (230, 105, 105, 105, 140), height=10)
        self.feature_note = tk.Label(
            body, text="Reference averages appear after Analyze.",
            bg=ui.CARD, fg=ui.MUTED, font=ui.font(9), anchor="w", justify="left")
        self.feature_note.pack(fill="x", pady=(10, 0))
        self.sections.append(c)

        # 4. Image Analysis
        c = ui.Card(self.work)
        c.pack(fill="x", pady=(0, 16))
        c.header(4, "Image Analysis",
                 "Nearest class mean by Euclidean distance (Lecture 10 similarity)")
        body = c.content()
        stats = tk.Frame(body, bg=ui.CARD)
        stats.pack(fill="x", pady=(0, 12))
        self.stat_real = ui.StatTile(stats, "DISTANCE TO REAL", "--", ui.SUCCESS)
        self.stat_fake = ui.StatTile(stats, "DISTANCE TO FAKE", "--", ui.DANGER)
        self.stat_margin = ui.StatTile(stats, "MARGIN d(FAKE) - d(REAL)", "--", ui.INFO)
        self.stat_modality = ui.StatTile(stats, "MODALITY", "--", ui.PRIMARY)
        for tile in (self.stat_real, self.stat_fake, self.stat_margin,
                     self.stat_modality):
            tile.pack(side="left", expand=True, fill="x", padx=(0, 10))
        self.distances_table = ui.DataTable(
            body, ("folder", "distance"), ("Class mean", "Euclidean distance"),
            (420, 160), height=6)
        self.analysis_box = self.textbox(body, 2)
        self.analysis_box.pack(fill="x", pady=(10, 0))
        self.sections.append(c)

        # 5. Prediction Result
        c = ui.Card(self.work)
        c.pack(fill="x", pady=(0, 16))
        c.header(5, "Prediction Result",
                 "Distance comparison — not a probability or a medical diagnosis")
        body = c.content()
        self.result_banner = tk.Frame(body, bg=ui.SUBTLE, padx=18, pady=16)
        self.result_banner.pack(fill="x")
        self.result = tk.Label(self.result_banner, text="Upload an image to begin",
                               bg=ui.SUBTLE, fg=ui.TEXT, font=ui.font(18, True))
        self.result.pack(side="left")
        self.modality_pill = ui.Pill(self.result_banner, "NO IMAGE", ui.CARD, ui.MUTED)
        self.modality_pill.pack(side="right")
        self.reliability = ui.Alert(body, "", "warning")
        self.sections.append(c)

        # 6. Suspicious Regions Visualization
        c = ui.Card(self.work)
        c.pack(fill="x", pady=(0, 16))
        c.header(6, "Suspicious Regions Visualization",
                 "Full original beside a separate annotated copy — no part is cropped or hidden")
        body = c.content()
        pair = tk.Frame(body, bg=ui.CARD)
        pair.pack(fill="x")
        self.region_views = [
            self.image_tile(pair, "Original image (full, unchanged)", (325, 325),
                            "UNCHANGED"),
            self.image_tile(pair, "Annotated copy (bounding boxes)", (325, 325),
                            "ANNOTATED"),
        ]
        options = tk.Frame(body, bg=ui.CARD, pady=12)
        options.pack(fill="x")
        tk.Checkbutton(options,
                       text="Overlay anomaly heatmap on the annotated copy",
                       variable=self.heatmap, command=self.show_regions,
                       bg=ui.CARD, fg=ui.TEXT, activebackground=ui.CARD,
                       activeforeground=ui.TEXT, selectcolor=ui.CARD,
                       highlightthickness=0, font=ui.font(9)).pack(side="left")
        self.region_pill = ui.Pill(options, "No analysis", ui.SUBTLE, ui.MUTED)
        self.region_pill.pack(side="right")
        self.region_box = self.textbox(body, 5, wrap="word")
        self.sections.append(c)

        # 7. Explanation of Results
        c = ui.Card(self.work)
        c.pack(fill="x", pady=(0, 16))
        c.header(7, "Explanation of Results",
                 "Every reason below is computed from the image and Dataset references")
        body = c.content()
        self.explain_title = tk.Label(body, text="Explanation of Results",
                                      bg=ui.CARD, fg=ui.PRIMARY,
                                      font=ui.font(13, True))
        self.explain_title.pack(anchor="w", pady=(0, 10))
        self.explain_box = self.textbox(body, 15, wrap="word")
        self.sections.append(c)

        # 8. Model Evaluation
        c = ui.Card(self.work)
        c.pack(fill="x", pady=(0, 10))
        c.header(8, "Model Evaluation",
                 "Optional — 30% held-out Test Set, completely separate from Analyze")
        body = c.content()
        row = tk.Frame(body, bg=ui.CARD)
        row.pack(fill="x", pady=(0, 10))
        self.eval_btn = ui.ActionButton(
            row, "Train & Evaluate on Held-out Test Set", self.evaluate,
            variant="secondary", icon="chart", padx=14, pady=7, size=9)
        self.eval_btn.pack(side="left")
        tk.Label(row, text="Loading reference data takes a few seconds.",
                 bg=ui.CARD, fg=ui.MUTED, font=ui.font(9)).pack(side="left", padx=14)
        self.eval_status = ui.Alert(body, "No evaluation run yet.", "neutral")
        self.eval_status.pack(fill="x", pady=(0, 10))
        tiles = tk.Frame(body, bg=ui.CARD)
        tiles.pack(fill="x", pady=(0, 10))
        self.eval_kpis = [ui.StatTile(tiles, t, "--", ui.PRIMARY)
                          for t in ("REAL/FAKE ACCURACY", "MODALITY ACCURACY",
                                    "TRAIN / TEST", "MACRO F1")]
        for tile in self.eval_kpis:
            tile.pack(side="left", expand=True, fill="x", padx=(0, 10))
        self.eval_box = self.textbox(body, 11, wrap="none")
        self.sections.append(c)

    def _set_initial_text(self):
        for text, widget in [
            ("Click Analyze Image to compare with dataset references.", self.analysis_box),
            ("Analyze an image to detect suspicious regions.", self.region_box),
            ("Click Analyze Image for a full explanation.", self.explain_box),
            ("No evaluation run yet.", self.eval_box),
        ]:
            self.write(widget, text)

    # ---------- Preserved backend actions ----------
    def upload(self):
        path = filedialog.askopenfilename(filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")])
        if not path:
            return
        try:
            p = Path(path)
            gray = preprocessing.read_gray(p)
            rgb = preprocessing.read_rgb(p)
            stages, features = feature_extraction.analyse(gray)
            colour = preprocessing.is_colour(p)
        except Exception as error:
            self.upload_alert.set(f"Cannot load file: {error}", "danger")
            messagebox.showerror("Unsupported file", str(error))
            return
        self.path, self.gray, self.rgb = p, gray, rgb
        self.colour, self.stages, self.features = colour, stages, features
        self.region_report = self.explain_data = self.predicted = None
        self.stages["Histogram (contrast stretch)"] = histogram_image(
            self.stages["Contrast stretch"])
        self.stage.configure(values=list(self.stages))
        self.stage.set("Contrast stretch")
        self.show(self.views[0], self.rgb, (285, 285))
        self.show_stage()
        self.show(self.region_views[0], self.rgb, (325, 325))
        self.show(self.region_views[1], self.rgb, (325, 325))
        self.upload_status.configure(text=f"{p.name}   •   {rgb.shape[1]} × {rgb.shape[0]} px")
        if colour:
            self.upload_alert.set(
                "Warning: this image is in colour; the Dataset is grayscale. "
                "The result may be unreliable.", "warning")
        else:
            self.upload_alert.set(
                f"Loaded {p.name} successfully. Click Analyze Image to continue.",
                "success")
        self.result.configure(text=f"Loaded: {p.name}", bg=ui.SUBTLE, fg=ui.TEXT)
        self.result_banner.configure(bg=ui.SUBTLE)
        self.modality_pill.set("NO IMAGE", ui.CARD, ui.MUTED)
        self.reliability.pack_forget()
        self.region_pill.set("No analysis", ui.SUBTLE, ui.MUTED)
        self.explain_title.configure(text="Explanation of Results")
        for stat in (self.stat_real, self.stat_fake, self.stat_margin,
                     self.stat_modality):
            stat.set("--", ui.PRIMARY)
        self._render_features_preview()
        self.write(self.analysis_box, "Click Analyze Image to compare with dataset references.")
        self.write(self.region_box, "Analyze an image to detect suspicious regions.")
        self.write(self.explain_box, "Click Analyze Image for a full explanation.")
        self._refresh_status()

    def _render_features_preview(self):
        self.feature_table.set_rows(
            [(name, f"{value:.3f}", "", "", "") for name, value in
             zip(feature_extraction.NAMES, self.features)])
        self.feature_note.configure(
            text="Reference averages appear after Analyze. Smallest Euclidean distance wins.")

    def show_stage(self):
        name = self.stage.get()
        if name in self.stages:
            self.show(self.views[1], self.stages[name], (285, 285))

    def show_regions(self):
        if self.rgb is None or self.region_report is None:
            return
        annotated = expl.annotate_regions(self.rgb, self.region_report,
                                          show_heatmap=self.heatmap.get())
        self.show(self.region_views[1], annotated, (325, 325))

    def ensure_model(self):
        """Training only (reference means); Evaluation stays a separate action."""
        if self.model is not None:
            return True
        try:
            with self.busy("Training reference model…"):
                self.model = detection.train_model()
            return True
        except Exception as error:
            messagebox.showwarning("Dataset", str(error))
            self._refresh_status()
            return False

    def evaluate(self):
        """Held-out Test Set evaluation: Accuracy, precision, recall, F1, confusion."""
        try:
            with self.busy("Evaluating on Test Set…"):
                self.model, text = detection.train_and_evaluate()
            self.write(self.eval_box, text)
            self._render_eval_kpis(text)
            self.eval_status.set("Evaluation complete — metrics from the held-out Test Set only.",
                                 "success")
            self._refresh_status()
            return text
        except Exception as error:
            self.eval_status.set(f"Evaluation failed: {error}", "danger")
            messagebox.showwarning("Dataset", str(error))
            return None

    def _render_eval_kpis(self, text):
        accs = re.findall(r"Accuracy:\s+([\d.]+)", text)
        counts = re.search(r"Images:\s+(\d+)\s+train:\s+(\d+)\s+test:\s+(\d+)", text)
        f1 = re.findall(r"Macro F1:\s+([\d.]+)", text)
        self.eval_kpis[0].set(accs[0] if len(accs) > 0 else "--", ui.SUCCESS)
        self.eval_kpis[1].set(accs[1] if len(accs) > 1 else "--", ui.INFO)
        self.eval_kpis[2].set(f"{counts.group(2)} / {counts.group(3)}"
                              if counts else "--", ui.PRIMARY)
        self.eval_kpis[3].set(f1[0] if f1 else "--", ui.PRIMARY)

    def analyze(self):
        if self.gray is None:
            self.upload_alert.set("Upload an image first before clicking Analyze.", "warning")
            messagebox.showinfo("No image", "Upload an image first.")
            return
        if not self.ensure_model():
            return
        try:
            with self.busy("Analyzing image…"):
                label, modality, d = self.model.predict(self.features)
                warnings = self.model.warnings(self.features, self.colour)
                data = self.model.explain(self.features, label, modality)
                region_report, _ = self.model.find_regions(self.stages, label, modality)
                self.predicted, self.explain_data, self.region_report = (
                    label, data, region_report)
                self._render(data, warnings, region_report)
        finally:
            self._refresh_status()

    def _render(self, data, warnings, region_report):
        label, modality = data["label"], data["modality"]
        d = data["d_real"], data["d_fake"]
        if warnings:
            self.result.configure(text="UNSUPPORTED / UNRELIABLE IMAGE",
                                  bg=ui.WARNING_SOFT, fg=ui.WARNING)
            self.result_banner.configure(bg=ui.WARNING_SOFT)
            self.modality_pill.set(modality, ui.CARD, ui.MUTED)
            self.reliability.set("; ".join(warnings), "warning")
            self.reliability.pack(fill="x", pady=(12, 0))
        else:
            color = ui.SUCCESS if label == "REAL" else ui.DANGER
            soft = ui.SUCCESS_SOFT if label == "REAL" else ui.DANGER_SOFT
            self.result.configure(text=f"Prediction: {label}", bg=soft, fg=color)
            self.result_banner.configure(bg=soft)
            self.modality_pill.set(modality.upper(), ui.CARD, color)
            self.reliability.pack_forget()
        seen_note = ("\nNOTE: this image was used for training, so it is not a fair test."
                     if detection.fingerprint(self.gray) in self.model.seen else "")

        # 3. Feature extraction table with Dataset reference averages.
        rows = [(it["feature"], f"{it['value']:.3f}", f"{it['real_ref']:.3f}",
                 f"{it['fake_ref']:.3f}", f"{it['contribution']:+.3f}")
                for it in data["features"]]
        tags = {i: ("positive" if it["contribution"] > 0 else "negative")
                for i, it in enumerate(data["features"])}
        self.feature_table.set_rows(rows, tags)
        self.feature_note.configure(
            text=f"Reference averages: training images of the same modality "
                 f"({data['real_folder']} / {data['fake_folder']}).  "
                 "d(REAL) - d(FAKE) > 0 favours REAL; < 0 favours FAKE. "
                 "Their sum equals d(REAL)^2 - d(FAKE)^2 exactly.")

        # 4. Image analysis: distances.
        self.stat_real.set(f"{d[0]:.3f}", ui.SUCCESS)
        self.stat_fake.set(f"{d[1]:.3f}", ui.DANGER)
        self.stat_margin.set(f"{data['margin']:+.3f}",
                             ui.SUCCESS if data["margin"] > 0 else ui.DANGER)
        self.stat_modality.set(modality.upper(), ui.PRIMARY)
        self.distances_table.set_rows(
            [(k, f"{v:.3f}") for k, v in data["all_distances"].items()])
        self.write(self.analysis_box, "\n".join([
            "Decision: Euclidean distance (Lecture 10) to nearest class mean. "
            "These are distances, not probabilities.",
            f"Smaller distance wins: {label} "
            f"(margin d(FAKE) - d(REAL) = {data['margin']:+.3f})."
            + seen_note,
        ]))

        # 6. Suspicious regions visualization.
        self.show_regions()
        h, w = self.rgb.shape[:2]
        if label == "FAKE" and region_report["regions"]:
            region_text = (
                f"Detected {len(region_report['regions'])} region(s) above the "
                f"training-derived threshold ({region_report['threshold']:.2f}, "
                f"{region_report['percentile']}th percentile of REAL training regions).\n"
                "The left image is the untouched original; the right image is a separate "
                "copy with bounding boxes drawn on the measured regions.\n"
                + expl.format_region_report(region_report, w, h))
        elif label == "FAKE":
            region_text = expl.format_region_report(region_report, w, h)
        else:
            region_text = (
                "Classified REAL: no suspicious-region boxes drawn.\n"
                f"For reference, {sum(r['block_count'] for r in region_report['regions'])}"
                "/64 regions exceeded the REAL anomaly threshold "
                f"({region_report['threshold']:.2f}).")
        self.write(self.region_box, region_text)
        n_regions = len(region_report["regions"]) if label == "FAKE" else 0
        self.region_pill.set(
            f"{n_regions} REGION{'S' if n_regions != 1 else ''}" if label == "FAKE"
            else "NO BOXES",
            ui.DANGER_SOFT if n_regions else ui.SUCCESS_SOFT,
            ui.DANGER if n_regions else ui.SUCCESS)

        # 7. Explainable results.
        self.explain_title.configure(
            text="Why is this Image Fake?" if label == "FAKE"
                 else "Why is this Image Classified as Real?")
        top = data["ranked"][:3]
        lines = [
            f"VERDICT: {label} ({modality})",
            f"Euclidean distance to REAL {modality} mean: {d[0]:.3f}",
            f"Euclidean distance to FAKE {modality} mean: {d[1]:.3f}",
            f"Because d({label}) is smaller by {abs(data['margin']):.3f}, the "
            f"nearest class mean is {label}. This is a distance comparison, not a "
            "probability or proof of AI generation.",
            "",
            "Most influential measured features (contribution = difference of "
            "squared distances to the two reference means):",
        ]
        for item in top:
            lines.append(
                f"  - {item['feature']}: {item['value']:.3f} "
                f"(REAL ref {item['real_ref']:.3f}, FAKE ref {item['fake_ref']:.3f}), "
                f"contribution {item['contribution']:+.3f} "
                f"-> favours {'REAL' if item['contribution'] > 0 else 'FAKE'}")
        lines += ["", "All extracted features vs Dataset reference averages:"]
        for item in data["features"]:
            lines.append(
                f"  {item['feature']:24}{item['value']:10.3f} "
                f"REAL {item['real_ref']:10.3f}  FAKE {item['fake_ref']:10.3f} "
                f"({item['contribution']:+.3f})")
        lines += ["", "Local DIP region analysis (Lecture 10):"]
        lines.append(expl.format_region_report(region_report, w, h))
        if warnings:
            lines += ["", "RELIABILITY WARNINGS: " + "; ".join(warnings)]
        lines += [seen_note] if seen_note else []
        lines += ["", "Academic prototype only. Reference averages come from the "
                  "training split; Evaluation uses a separate held-out Test Set."]
        self.write(self.explain_box, "\n".join(lines))


class WelcomeDialog:
    """Professional welcome popup shown once each time the GUI is launched."""

    WIDTH, HEIGHT = 520, 400

    def __init__(self, root):
        self.root = root
        self._closing = False
        win = self.win = tk.Toplevel(root)
        root.update_idletasks()
        rw = root.winfo_width() if root.winfo_width() > 100 else root.winfo_reqwidth()
        rh = root.winfo_height() if root.winfo_height() > 100 else root.winfo_reqheight()
        rx = root.winfo_rootx() or max(0, (root.winfo_screenwidth() - rw) // 2)
        ry = root.winfo_rooty() or max(0, (root.winfo_screenheight() - rh) // 2)
        x = max(0, rx + (rw - self.WIDTH) // 2)
        y = max(0, ry + (rh - self.HEIGHT) // 2)
        # Set geometry BEFORE overriding the window decorations so Windows keeps
        # the centred position instead of resetting it to (0, 0).
        win.geometry(f"{self.WIDTH}x{self.HEIGHT}+{x}+{y}")
        win.overrideredirect(True)
        win.configure(bg=ui.BG)
        win.resizable(False, False)
        win.transient(root)
        win.update_idletasks()
        win.attributes("-alpha", 0.0)
        win.attributes("-topmost", True)

        bg = tk.Canvas(win, bg=ui.BG, highlightthickness=0, bd=0)
        bg.place(relx=0, rely=0, relwidth=1, relheight=1)
        ui.round_rect(bg, 8, 10, self.WIDTH - 4, self.HEIGHT - 4, 16,
                      fill=ui.SHADOW, outline="")
        ui.round_rect(bg, 2, 2, self.WIDTH - 10, self.HEIGHT - 10, 16,
                      fill=ui.CARD, outline=ui.BORDER)

        shell = tk.Frame(win, bg=ui.CARD)
        shell.place(relx=0.02, rely=0.02, relwidth=0.96, relheight=0.96)
        center = tk.Frame(shell, bg=ui.CARD)
        center.pack(expand=True, fill="both", padx=24, pady=18)

        # Welcome icon: teal brand badge with a medical cross.
        icon = tk.Canvas(center, width=70, height=70, bg=ui.CARD,
                         highlightthickness=0, bd=0)
        icon.create_oval(2, 2, 68, 68, fill=ui.PRIMARY_SOFT, outline="")
        icon.create_oval(8, 8, 62, 62, fill=ui.PRIMARY, outline="")
        icon.create_line(35, 20, 35, 50, fill="#FFFFFF", width=5,
                         capstyle="round")
        icon.create_line(20, 35, 50, 35, fill="#FFFFFF", width=5,
                         capstyle="round")
        icon.pack(pady=(2, 14))

        ui.Pill(center, "WELCOME", ui.PRIMARY_SOFT, ui.PRIMARY).pack(pady=(0, 10))

        # Greeting with a small vector heart (no emoji font dependency).
        greet = tk.Frame(center, bg=ui.CARD)
        greet.pack()
        tk.Label(greet, text="Hello, Welcome Dr. Ashgan!", bg=ui.CARD,
                 fg=ui.TEXT, font=ui.font(17, True)).pack(side="left")
        heart = tk.Canvas(greet, width=20, height=20, bg=ui.CARD,
                          highlightthickness=0, bd=0)
        r = 7.0
        cx, cy = 10.0, 9.0
        heart.create_oval(cx - r, cy - r * 0.75, cx + r * 0.15,
                          cy + r * 0.3, fill="#EF4444", outline="")
        heart.create_oval(cx - r * 0.15, cy - r * 0.75, cx + r,
                          cy + r * 0.3, fill="#EF4444", outline="")
        heart.create_polygon(cx - r * 0.92, cy - r * 0.1,
                             cx + r * 0.92, cy - r * 0.1,
                             cx, cy + r * 1.25, fill="#EF4444", outline="")
        heart.pack(side="left", padx=(5, 0), pady=(0, 2))

        tk.Label(center, text="Would you upload an image, please?", bg=ui.CARD,
                 fg=ui.PRIMARY, font=ui.font(13, True)).pack(pady=(12, 6))
        tk.Label(center,
                 text="Select a CT, MRI or X-ray scan to begin the DIP analysis.",
                 bg=ui.CARD, fg=ui.MUTED, font=ui.font(9)).pack()
        tk.Frame(center, bg=ui.BORDER, height=1).pack(fill="x", pady=18)

        self.start_btn = ui.ActionButton(center, "Let's Start", self.close,
                                         variant="primary", icon="play",
                                         padx=26, pady=9, size=11)
        self.start_btn.pack()
        tk.Label(center, text="Medical Fake Detector  •  DIP Analysis Suite",
                 bg=ui.CARD, fg=ui.FAINT, font=ui.font(8)).pack(pady=(14, 0))

        win.lift()
        win.grab_set()
        win.focus_force()
        win.bind("<Escape>", lambda e: self.close())
        win.bind("<Return>", lambda e: self.close())
        self._fade_in()

    def _fade_in(self):
        """Smooth 150 ms fade-in (no timer callbacks that could be collected)."""
        for step in range(1, 7):
            self.win.attributes("-alpha", step / 6)
            self.win.update_idletasks()
            time.sleep(0.025)
        self.win.lift()

    def close(self):
        """Dismiss the popup and return focus to the main window."""
        if self._closing:
            return
        self._closing = True
        self.win.grab_release()
        self.win.attributes("-topmost", False)
        self._fade_out()

    def _fade_out(self):
        for step in range(4, -1, -1):
            self.win.attributes("-alpha", step / 4)
            self.win.update_idletasks()
            time.sleep(0.015)
        self.win.destroy()
        self.root.focus_set()


def _open_welcome(root):
    """Module-level callback so Tk's after() keeps a valid reference."""
    WelcomeDialog(root)


def main():
    root = tk.Tk()
    App(root)
    root.update_idletasks()
    # Shown once per launch, before the user starts working in the main window.
    root.after(120, _open_welcome, root)
    root.mainloop()


if __name__ == "__main__":
    main()
