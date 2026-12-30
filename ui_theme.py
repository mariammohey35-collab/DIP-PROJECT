"""Reusable Tkinter design system for Medical Fake Detector.

Standard library only (tkinter / ttk). Provides a consistent clinical-SaaS
palette, rounded cards, hover buttons, sidebar navigation, badges, alerts,
stat tiles and striped data tables.
"""
import tkinter as tk
from tkinter import ttk

# ---------- Design tokens ----------
NAVY = "#0F172A"
NAVY_SOFT = "#1E293B"
NAVY_HOVER = "#263449"
NAVY_TEXT = "#CBD5E1"

BG = "#F1F5F9"
CARD = "#FFFFFF"
SUBTLE = "#F8FAFC"
BORDER = "#E2E8F0"
SHADOW = "#E4EAF2"

TEXT = "#0F172A"
MUTED = "#64748B"
FAINT = "#94A3B8"

PRIMARY = "#0D9488"
PRIMARY_HOVER = "#0F766E"
PRIMARY_SOFT = "#CCFBF1"

INFO = "#0284C7"
INFO_SOFT = "#E0F2FE"
SUCCESS = "#059669"
SUCCESS_SOFT = "#D1FAE5"
DANGER = "#DC2626"
DANGER_SOFT = "#FEE2E2"
WARNING = "#D97706"
WARNING_SOFT = "#FEF3C7"

FONT = "Segoe UI"
MONO = "Consolas"


def configure_styles():
    """Configure ttk widgets to match the light clinical theme."""
    style = ttk.Style()
    style.theme_use("clam")
    style.configure("App.TCombobox", fieldbackground=CARD, background=CARD,
                    foreground=TEXT, bordercolor=BORDER, lightcolor=BORDER,
                    darkcolor=BORDER, arrowcolor=MUTED, padding=(8, 6))
    style.map("App.TCombobox", fieldbackground=[("readonly", CARD)],
              bordercolor=[("focus", PRIMARY)])
    style.configure("App.Treeview", background=CARD, fieldbackground=CARD,
                    foreground=TEXT, rowheight=27, borderwidth=0,
                    font=(FONT, 9))
    style.map("App.Treeview", background=[("selected", PRIMARY_SOFT)],
              foreground=[("selected", TEXT)])
    style.configure("App.Treeview.Heading", background=SUBTLE,
                    foreground=MUTED, font=(FONT, 9, "bold"),
                    relief="flat", padding=(8, 7))
    style.map("App.Treeview.Heading", background=[("active", "#EEF2F7")])
    style.configure("App.Horizontal.TProgressbar", background=PRIMARY,
                    troughcolor=PRIMARY_SOFT, borderwidth=0,
                    lightcolor=PRIMARY, darkcolor=PRIMARY, thickness=4)


def round_rect(canvas, x1, y1, x2, y2, radius=12, **kwargs):
    """Draw a smooth rounded rectangle on a tk.Canvas."""
    r = max(2, min(radius, (x2 - x1) / 2, (y2 - y1) / 2))
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
           x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
           x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return canvas.create_polygon(pts, smooth=True, **kwargs)


def font(size=10, bold=False, mono=False):
    return (MONO if mono else FONT, size, "bold" if bold else "normal")


# ---------- Icons (small vector glyphs, no external font dependency) ----------
def draw_icon(canvas, kind, color, size=18):
    s = size
    c, m = color, max(1.4, s / 12.0)
    cx = cy = s / 2.0
    def line(*coords):
        canvas.create_line(*coords, fill=c, width=m, capstyle="round",
                           joinstyle="round")
    if kind == "upload":
        line(cx, s * 0.78, cx, s * 0.24)
        line(cx - s * 0.2, s * 0.44, cx, s * 0.22, cx + s * 0.2, s * 0.44)
        line(s * 0.16, s * 0.78, s * 0.16, s * 0.88, s * 0.84, s * 0.88,
             s * 0.84, s * 0.78)
    elif kind == "sliders":
        for i, xf in enumerate((0.3, 0.5, 0.7)):
            x = s * xf
            line(x, s * 0.16, x, s * 0.84)
            y = s * (0.36 + 0.14 * (i % 2))
            canvas.create_oval(x - s * 0.09, y - s * 0.09,
                               x + s * 0.09, y + s * 0.09,
                               fill=c, outline="")
    elif kind == "table":
        canvas.create_rectangle(s * 0.14, s * 0.18, s * 0.86, s * 0.82,
                                outline=c, width=m)
        line(s * 0.14, s * 0.42, s * 0.86, s * 0.42)
        line(s * 0.14, s * 0.62, s * 0.86, s * 0.62)
        line(s * 0.45, s * 0.42, s * 0.45, s * 0.82)
    elif kind == "target":
        canvas.create_oval(s * 0.18, s * 0.18, s * 0.82, s * 0.82,
                           outline=c, width=m)
        canvas.create_oval(s * 0.37, s * 0.37, s * 0.63, s * 0.63,
                           outline=c, width=m)
        canvas.create_oval(cx - m, cy - m, cx + m, cy + m, fill=c, outline="")
    elif kind == "shield":
        canvas.create_polygon(cx, s * 0.12, s * 0.84, s * 0.28,
                              s * 0.80, s * 0.62, cx, s * 0.88,
                              s * 0.20, s * 0.62, s * 0.16, s * 0.28,
                              outline=c, fill="", width=m, smooth=True)
        line(cx - s * 0.14, s * 0.5, cx - s * 0.03, s * 0.61,
             cx + s * 0.16, s * 0.40)
    elif kind == "heat":
        canvas.create_rectangle(s * 0.14, s * 0.14, s * 0.86, s * 0.86,
                                outline=c, width=m)
        for xf in (0.38, 0.62):
            line(s * xf, s * 0.14, s * xf, s * 0.86)
        for yf in (0.38, 0.62):
            line(s * 0.14, s * yf, s * 0.86, s * yf)
        canvas.create_rectangle(s * 0.38, s * 0.38, s * 0.62, s * 0.62,
                                fill=c, outline="")
    elif kind == "book":
        line(s * 0.18, s * 0.20, s * 0.46, s * 0.20, s * 0.46, s * 0.82,
             s * 0.18, s * 0.82, s * 0.18, s * 0.20)
        line(s * 0.54, s * 0.20, s * 0.82, s * 0.20, s * 0.82, s * 0.82,
             s * 0.54, s * 0.82, s * 0.54, s * 0.20)
        line(s * 0.25, s * 0.38, s * 0.39, s * 0.38)
        line(s * 0.61, s * 0.38, s * 0.75, s * 0.38)
    elif kind == "chart":
        line(s * 0.14, s * 0.84, s * 0.86, s * 0.84)
        for xf, hf in ((0.30, 0.48), (0.50, 0.28), (0.70, 0.60)):
            canvas.create_rectangle(s * (xf - 0.06), s * hf,
                                    s * (xf + 0.06), s * 0.82,
                                    outline=c, width=m)
    elif kind == "play":
        canvas.create_polygon(s * 0.30, s * 0.20, s * 0.80, s * 0.50,
                              s * 0.30, s * 0.80, fill=c, outline="")
    elif kind == "folder":
        canvas.create_polygon(s * 0.12, s * 0.28, s * 0.40, s * 0.28,
                              s * 0.48, s * 0.38, s * 0.88, s * 0.38,
                              s * 0.88, s * 0.82, s * 0.12, s * 0.82,
                              outline=c, fill="", width=m)
    elif kind == "alert":
        canvas.create_polygon(cx, s * 0.16, s * 0.86, s * 0.80,
                              s * 0.14, s * 0.80, outline=c, fill="",
                              width=m)
        line(cx, s * 0.38, cx, s * 0.58)
        canvas.create_oval(cx - m * 0.7, s * 0.65 - m * 0.7,
                           cx + m * 0.7, s * 0.65 + m * 0.7, fill=c, outline="")
    elif kind == "check":
        canvas.create_oval(s * 0.14, s * 0.14, s * 0.86, s * 0.86,
                           outline=c, width=m)
        line(s * 0.32, s * 0.52, s * 0.46, s * 0.66, s * 0.70, s * 0.36)
    elif kind == "scan":
        for x1, y1, x2, y2 in ((0.14, 0.14, 0.38, 0.14), (0.14, 0.14, 0.14, 0.38),
                               (0.86, 0.14, 0.62, 0.14), (0.86, 0.14, 0.86, 0.38),
                               (0.14, 0.86, 0.38, 0.86), (0.14, 0.86, 0.14, 0.62),
                               (0.86, 0.86, 0.62, 0.86), (0.86, 0.86, 0.86, 0.62)):
            line(s * x1, s * y1, s * x2, s * y2)
        line(s * 0.14, s * 0.5, s * 0.86, s * 0.5)


class Icon(tk.Canvas):
    def __init__(self, parent, kind, color, size=18):
        super().__init__(parent, width=size, height=size, bg=parent["bg"],
                         highlightthickness=0, bd=0)
        draw_icon(self, kind, color, size)
        self.pack_propagate(False)


# ---------- Cards & layout primitives ----------
class Card(tk.Frame):
    """White rounded card with a subtle shadow and consistent inner padding."""

    def __init__(self, parent, pad=20, top_pad=16, bottom_pad=14):
        super().__init__(parent, bg=BG)
        self._canvas = tk.Canvas(self, bg=BG, highlightthickness=0, bd=0)
        self._canvas.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.body = tk.Frame(self, bg=CARD, padx=pad, pady=0)
        self.body.pack(padx=8, pady=(8, 10), fill="x")
        self._top_pad, self._bottom_pad = top_pad, bottom_pad
        self.bind("<Configure>", lambda e: self._redraw())
        self.body.bind("<Configure>", lambda e: self._redraw())

    def _redraw(self):
        w, h = self.winfo_width(), self.winfo_height()
        if w < 24 or h < 24:
            return
        c = self._canvas
        c.delete("all")
        round_rect(c, 3, 4, w - 2, h - 2, 12, fill=SHADOW, outline="")
        round_rect(c, 0, 0, w - 4, h - 4, 12, fill=CARD, outline=BORDER)

    def header(self, number, title, subtitle="", right=None):
        """Standard section header with numbered accent badge."""
        row = tk.Frame(self.body, bg=CARD)
        row.pack(fill="x", pady=(self._top_pad, 12))
        badge = tk.Frame(row, bg=PRIMARY_SOFT, padx=8, pady=3)
        badge.pack(side="left", padx=(0, 10))
        tk.Label(badge, text=f"{number:02d}", bg=PRIMARY_SOFT, fg=PRIMARY,
                 font=font(9, True)).pack()
        texts = tk.Frame(row, bg=CARD)
        texts.pack(side="left", fill="x", expand=True)
        tk.Label(texts, text=title, bg=CARD, fg=TEXT,
                 font=font(13, True)).pack(anchor="w")
        if subtitle:
            tk.Label(texts, text=subtitle, bg=CARD, fg=MUTED,
                     font=font(9)).pack(anchor="w", pady=(2, 0))
        if right is not None:
            right.pack(side="right")
        return row

    def content(self):
        frame = tk.Frame(self.body, bg=CARD)
        frame.pack(fill="both", expand=True, pady=(0, self._bottom_pad))
        return frame


# ---------- Buttons ----------
class ActionButton(tk.Frame):
    """Flat modern button with real hover feedback and optional icon."""

    STYLES = {
        "primary": (PRIMARY, PRIMARY_HOVER, "#FFFFFF", PRIMARY, PRIMARY),
        "secondary": (CARD, "#F1F5F9", TEXT, BORDER, MUTED),
        "ghost": (NAVY_SOFT, NAVY_HOVER, NAVY_TEXT, NAVY_SOFT, NAVY_TEXT),
        "success": (SUCCESS, "#047857", "#FFFFFF", SUCCESS, SUCCESS),
        "danger": (DANGER, "#B91C1C", "#FFFFFF", DANGER, DANGER),
    }

    def __init__(self, parent, text, command, variant="primary", icon=None,
                 padx=16, pady=8, size=10):
        bg, hover, fg, border, icon_color = self.STYLES[variant]
        super().__init__(parent, bg=bg, highlightbackground=border,
                         highlightthickness=1, bd=0)
        self._bg, self._hover, self._fg = bg, hover, fg
        self._enabled = True
        self._border = border
        inner = tk.Frame(self, bg=bg)
        inner.pack(padx=padx, pady=pady)
        self._icon_kind = icon
        if icon:
            ic = tk.Canvas(inner, width=16, height=16, bg=bg,
                           highlightthickness=0, bd=0)
            draw_icon(ic, icon, icon_color, 16)
            ic.pack(side="left", padx=(0, 8))
            self._icon_canvas = ic
        self._label = tk.Label(inner, text=text, bg=bg, fg=fg,
                               font=font(size, True), cursor="hand2")
        self._label.pack(side="left")
        self._inner = inner
        for widget in (self, inner, self._label):
            widget.bind("<Enter>", self._on_enter)
            widget.bind("<Leave>", self._on_leave)
            widget.bind("<Button-1>", self._on_click)
        self._command = command

    def _on_enter(self, event=None):
        if self._enabled:
            self._paint(self._hover)

    def _on_leave(self, event=None):
        if self._enabled:
            self._paint(self._bg)

    def _on_click(self, event=None):
        if self._enabled and self._command:
            self._command()

    def _paint(self, color):
        self.configure(bg=color)
        self._inner.configure(bg=color)
        self._label.configure(bg=color)
        if hasattr(self, "_icon_canvas"):
            self._icon_canvas.configure(bg=color)
            self._icon_canvas.delete("all")
            variant_icon = getattr(self, "_icon_kind", None)
            if variant_icon:
                draw_icon(self._icon_canvas, variant_icon,
                          "#FFFFFF" if self._bg in (PRIMARY, SUCCESS, DANGER)
                          else MUTED, 16)

    def set_enabled(self, enabled):
        self._enabled = enabled
        state = "hand2" if enabled else "arrow"
        fg = self._fg if enabled else FAINT
        self._label.configure(cursor=state, fg=fg)
        self._paint(self._bg)

    def configure_text(self, text):
        self._label.configure(text=text)


class NavItem(tk.Frame):
    """Sidebar navigation item with icon, label, number and active state."""

    def __init__(self, parent, number, title, icon, command):
        super().__init__(parent, bg=NAVY, padx=10, pady=0)
        self._number, self._title, self._icon = number, title, icon
        self._command = command
        self._active = False
        self._inner = tk.Frame(self, bg=NAVY)
        self._inner.pack(fill="x", pady=3, padx=2)
        self._indicator = tk.Frame(self._inner, bg=NAVY, width=3)
        self._indicator.pack(side="left", fill="y", padx=(0, 8))
        self._icon_canvas = tk.Canvas(self._inner, width=18, height=18,
                                      bg=NAVY, highlightthickness=0, bd=0)
        draw_icon(self._icon_canvas, icon, NAVY_TEXT, 18)
        self._icon_canvas.pack(side="left", padx=(0, 10))
        self._label = tk.Label(self._inner, text=title, bg=NAVY, fg=NAVY_TEXT,
                               font=font(10), anchor="w")
        self._label.pack(side="left", fill="x", expand=True)
        self._num = tk.Label(self._inner, text=f"{number:02d}", bg=NAVY,
                             fg=FAINT, font=font(8))
        self._num.pack(side="right")
        for w in (self, self._inner, self._label, self._num, self._icon_canvas):
            w.bind("<Enter>", self._enter)
            w.bind("<Leave>", self._leave)
            w.bind("<Button-1>", lambda e: self._command())

    def _enter(self, e=None):
        if not self._active:
            self._set_bg(NAVY_HOVER, TEXT)

    def _leave(self, e=None):
        if not self._active:
            self._set_bg(NAVY, NAVY_TEXT)

    def _set_bg(self, bg, fg):
        for w in (self, self._inner, self._icon_canvas):
            w.configure(bg=bg)
        self._label.configure(bg=bg, fg=fg)
        self._num.configure(bg=bg)
        self._indicator.configure(bg=PRIMARY if self._active else bg)
        draw_icon(self._icon_canvas, self._icon,
                  PRIMARY if self._active else fg, 18)

    def set_active(self, active):
        self._active = active
        self._set_bg(NAVY_HOVER if active else NAVY,
                     "#FFFFFF" if active else NAVY_TEXT)
        self._indicator.configure(bg=PRIMARY if active else NAVY)
        self._num.configure(fg=PRIMARY if active else FAINT)


# ---------- Alerts, pills, stat tiles ----------
class Alert(tk.Frame):
    """Inline contextual notification banner."""

    KINDS = {
        "info": (INFO_SOFT, INFO, "info"),
        "success": (SUCCESS_SOFT, SUCCESS, "check"),
        "warning": (WARNING_SOFT, WARNING, "alert"),
        "danger": (DANGER_SOFT, DANGER, "alert"),
        "neutral": (SUBTLE, MUTED, "folder"),
    }

    def __init__(self, parent, message="", kind="neutral"):
        bg, fg, icon = self.KINDS[kind]
        super().__init__(parent, bg=bg, padx=12, pady=8)
        self._icon = tk.Canvas(self, width=16, height=16, bg=bg,
                               highlightthickness=0, bd=0)
        draw_icon(self._icon, icon, fg, 16)
        self._icon.pack(side="left", padx=(0, 9))
        self._label = tk.Label(self, text=message, bg=bg, fg=fg,
                               font=font(9), anchor="w", justify="left",
                               wraplength=760)
        self._label.pack(side="left", fill="x", expand=True)
        self._bg, self._fg, self._icon_kind = bg, fg, icon
        self.bind("<Configure>", self._resize)

    def _resize(self, event=None):
        self._label.configure(wraplength=max(200, self.winfo_width() - 44))

    def set(self, message, kind="neutral"):
        bg, fg, icon = self.KINDS[kind]
        self.configure(bg=bg)
        self._icon.configure(bg=bg)
        draw_icon(self._icon, icon, fg, 16)
        self._label.configure(text=message, bg=bg, fg=fg)
        self._bg, self._fg, self._icon_kind = bg, fg, icon

    def clear(self):
        self.set("", "neutral")
        self.pack_forget()


class Pill(tk.Frame):
    def __init__(self, parent, text, bg=PRIMARY_SOFT, fg=PRIMARY):
        super().__init__(parent, bg=bg, padx=10, pady=4)
        self._label = tk.Label(self, text=text, bg=bg, fg=fg, font=font(9, True))
        self._label.pack()

    def set(self, text, bg=PRIMARY_SOFT, fg=PRIMARY):
        self.configure(bg=bg)
        self._label.configure(text=text, bg=bg, fg=fg)


class StatTile(tk.Frame):
    """Compact KPI tile for decision metrics."""

    def __init__(self, parent, title, value="--", accent=PRIMARY):
        super().__init__(parent, bg=SUBTLE, highlightbackground=BORDER,
                         highlightthickness=1, padx=12, pady=9)
        self._title = tk.Label(self, text=title, bg=SUBTLE, fg=MUTED,
                               font=font(8, True))
        self._title.pack(anchor="w")
        self._value = tk.Label(self, text=value, bg=SUBTLE, fg=accent,
                               font=font(15, True))
        self._value.pack(anchor="w", pady=(3, 0))

    def set(self, value, accent=PRIMARY):
        self._value.configure(text=value, fg=accent)


class DataTable:
    """Styled ttk.Treeview with striped rows, scrollbar and easy row updates."""

    def __init__(self, parent, columns, headings, widths, height=8):
        self.frame = tk.Frame(parent, bg=CARD, highlightbackground=BORDER,
                              highlightthickness=1)
        self.frame.pack(fill="x")
        self.tree = ttk.Treeview(self.frame, columns=columns, show="headings",
                                 height=height, style="App.Treeview")
        for col, heading, width in zip(columns, headings, widths):
            self.tree.heading(col, text=heading,
                              anchor="w" if col == columns[0] else "e")
            self.tree.column(col, width=width, anchor="w" if col == columns[0] else "e",
                             stretch=(col == columns[0]))
        scroll = ttk.Scrollbar(self.frame, orient="vertical",
                               command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(side="left", fill="both", expand=True)
        self.tree.tag_configure("odd", background=SUBTLE)
        self.tree.tag_configure("positive", foreground=SUCCESS)
        self.tree.tag_configure("negative", foreground=DANGER)
        self._columns = columns

    def set_rows(self, rows, tags=None):
        self.tree.delete(*self.tree.get_children())
        for idx, row in enumerate(rows):
            tag = "odd" if idx % 2 else None
            if tags and idx in tags:
                tag = tags[idx]
            self.tree.insert("", "end", values=row, tags=(tag,) if tag else ())
