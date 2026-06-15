import cv2
import torch
from ultralytics import YOLO
from collections import defaultdict
import os
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

DEFAULT_MODEL     = "D:\\CountPIG\\porkchop\\code\\runs\\detect\\trainlockon\\weights\\best.pt"
DEFAULT_VIDEO     = "D:\\CountPIG\\porkchop\\pig1.mp4"
LINE_POSITION     = 0.45
CONF_THRESHOLD    = 0.45
IOU_THRESHOLD     = 0.70
MIN_STABLE_FRAMES = 4
TRACKER           = "bytetrack.yaml"
SAVE_OUTPUT       = True
OUTPUT_PATH       = "output_pig_count.mp4"

def run_detection(cfg, on_count_update, on_status_update, stop_event):
    """Detection thread — calls callbacks to update GUI."""

    on_status_update("กำลังโหลดโมเดล...")

    if not os.path.exists(cfg["model"]):
        on_status_update(f"ไม่พบโมเดล: {cfg['model']}")
        return

    model  = YOLO(cfg["model"])
    device = 0 if torch.cuda.is_available() else "cpu"

    # เปิด source
    if cfg["source_type"] == "video":
        if not os.path.exists(cfg["source"]):
            on_status_update(f"ไม่พบไฟล์: {cfg['source']}")
            return
        cap = cv2.VideoCapture(cfg["source"])
    else:
        cap = cv2.VideoCapture(cfg["source"])
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        on_status_update("เปิด source ไม่ได้")
        return

    frame_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))  or 640
    frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps_src      = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    line_y       = int(frame_h * cfg["line_pos"])

    writer = None
    if cfg["save_output"]:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(cfg["output_path"], fourcc, fps_src, (frame_w, frame_h))

    counted_ids       = set()
    pig_count         = 0
    last_y            = {}
    track_frame_count = defaultdict(int)
    prev_time         = time.time()
    frame_idx         = 0

    on_status_update(f"กำลังทำงาน | {'GPU' if device==0 else 'CPU'} | {frame_w}x{frame_h}")

    while cap.isOpened() and not stop_event.is_set():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        results = model.track(
            frame,
            persist=True,
            tracker=cfg["tracker"],
            conf=cfg["conf"],
            iou=cfg["iou"],
            device=device,
            verbose=False,
            classes=[0],
        )

        active_ids = 0

        if results[0].boxes.id is not None:
            boxes     = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs     = results[0].boxes.conf.cpu().numpy()
            active_ids = len(track_ids)

            for box, track_id, conf in zip(boxes, track_ids, confs):
                x1, y1, x2, y2 = map(int, box)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                track_frame_count[track_id] += 1
                if track_frame_count[track_id] < cfg["stable_frames"]:
                    continue

                if track_id in last_y:
                    prev_cy = last_y[track_id]
                    crossed = ((prev_cy < line_y <= cy) or (prev_cy > line_y >= cy))
                    if crossed and track_id not in counted_ids:
                        counted_ids.add(track_id)
                        pig_count += 1
                        on_count_update(pig_count, active_ids)

                last_y[track_id] = cy

                color = (0, 200, 255) if track_id in counted_ids else (255, 180, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"#{track_id} {conf:.2f}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
                cv2.rectangle(frame, (x1, y1-lh-6), (x1+lw+4, y1), color, -1)
                cv2.putText(frame, label, (x1+2, y1-3),
                            cv2.FONT_HERSHEY_DUPLEX, 0.45, (0, 0, 0), 1)
                cv2.circle(frame, (cx, cy), 4, color, -1)

            # cleanup stale
            active_set = set(track_ids)
            for tid in [t for t in last_y if t not in active_set]:
                del last_y[tid]

        # Draw UI on frame
        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        cv2.line(frame, (0, line_y), (frame_w, line_y), (0, 255, 100), 3)
        cv2.putText(frame, "COUNT LINE", (frame_w//2-70, line_y-10),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 100), 1)
        cv2.rectangle(frame, (10, 10), (200, 110), (20, 20, 20), -1)
        cv2.rectangle(frame, (10, 10), (200, 110), (0, 255, 100), 2)
        cv2.putText(frame, "PIGS COUNTED", (18, 38),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 100), 1)
        cv2.putText(frame, str(pig_count), (18, 95),
                    cv2.FONT_HERSHEY_DUPLEX, 2.2, (255, 255, 255), 3)
        cv2.putText(frame, f"FPS:{fps:.0f} Track:{active_ids}",
                    (frame_w-190, 35), cv2.FONT_HERSHEY_DUPLEX, 0.5, (200, 200, 200), 1)

        if total_frames > 0:
            pct = int(frame_idx / total_frames * 100)
            on_status_update(f"กำลังทำงาน | เฟรม {frame_idx}/{total_frames} ({pct}%) | หมู: {pig_count}")

        if writer:
            writer.write(frame)

        cv2.imshow("PORKCHOP — กด Q เพื่อหยุด", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    on_status_update(f"✅ เสร็จแล้ว | นับได้ {pig_count} ตัว")
    on_count_update(pig_count, 0)

# ═══════════════════════════════════════════════
#  GUI
# ═══════════════════════════════════════════════
class PorkchopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Pig Counter")
        self.root.geometry("620x640")
        self.root.configure(bg="#0f0f0f")
        self.root.resizable(False, False)

        self.detect_thread = None
        self.stop_event    = threading.Event()
        self._build_ui()

    # ── UI Builder ───────────────────────────────────────────────────────────
    def _build_ui(self):
        BG    = "#0f0f0f"
        CARD  = "#1a1a1a"
        GREEN = "#00ff64"
        GRAY  = "#888888"
        WHITE = "#ffffff"
        FONT  = ("Segoe UI", 10)
        FONT_B= ("Segoe UI", 10, "bold")

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TCombobox",
                        fieldbackground="#1a1a1a",
                        background="#1a1a1a",
                        foreground=WHITE,
                        selectbackground="#00ff64",
                        selectforeground="#000")

        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(self.root, bg="#0f0f0f")
        hdr.pack(fill="x", padx=20, pady=(18, 4))
        tk.Label(hdr, text="PORKCHOP", font=("Segoe UI", 20, "bold"),
                 fg=GREEN, bg=BG).pack(side="left")
        tk.Label(hdr, text="Pig Counter", font=("Segoe UI", 10),
                 fg=GRAY, bg=BG).pack(side="left", padx=(10, 0), pady=(8, 0))

        ttk.Separator(self.root).pack(fill="x", padx=20, pady=6)

        # ── Model ─────────────────────────────────────────────────────────────
        self._section(self.root, "MODEL")
        mf = tk.Frame(self.root, bg=CARD, bd=0, relief="flat")
        mf.pack(fill="x", padx=20, pady=(0, 10))
        mf.configure(highlightbackground="#333", highlightthickness=1)

        self.model_var = tk.StringVar(value=DEFAULT_MODEL)
        e = tk.Entry(mf, textvariable=self.model_var, bg="#111", fg=WHITE,
                     insertbackground=WHITE, font=FONT, bd=0, relief="flat")
        e.pack(side="left", fill="x", expand=True, padx=(10, 0), pady=8, ipady=4)
        self._btn(mf, "เลือก", self._browse_model, small=True).pack(side="right", padx=8, pady=6)

        # ── Source ────────────────────────────────────────────────────────────
        self._section(self.root, "SOURCE")
        sf = tk.Frame(self.root, bg=CARD)
        sf.pack(fill="x", padx=20, pady=(0, 6))
        sf.configure(highlightbackground="#333", highlightthickness=1)

        # Radio
        self.source_type = tk.StringVar(value="video")
        rf = tk.Frame(sf, bg=CARD)
        rf.pack(fill="x", padx=10, pady=(8, 4))

        for val, txt in [("video", "ไฟล์วิดีโอ"), ("webcam", "กล้อง USB / Webcam"), ("stream", "IP Camera / Stream")]:
            tk.Radiobutton(rf, text=txt, variable=self.source_type, value=val,
                           bg=CARD, fg=WHITE, selectcolor="#003322",
                           activebackground=CARD, activeforeground=GREEN,
                           font=FONT, command=self._on_source_change
                           ).pack(side="left", padx=10)

        # Video path row
        self.video_frame = tk.Frame(sf, bg=CARD)
        self.video_frame.pack(fill="x", padx=10, pady=(0, 8))
        self.video_var = tk.StringVar(value=DEFAULT_VIDEO)
        tk.Entry(self.video_frame, textvariable=self.video_var, bg="#111", fg=WHITE,
                 insertbackground=WHITE, font=FONT, bd=0, relief="flat"
                 ).pack(side="left", fill="x", expand=True, ipady=4)
        self._btn(self.video_frame, "เลือก", self._browse_video, small=True).pack(side="right", padx=(6, 0))

        # Webcam row
        self.cam_frame = tk.Frame(sf, bg=CARD)
        tk.Label(self.cam_frame, text="กล้อง index:", fg=GRAY, bg=CARD, font=FONT).pack(side="left")
        self.cam_var = tk.StringVar(value="0")

        # สแกนกล้องที่มี
        cams = self._list_cameras()
        cam_opts = [str(i) for i in cams] if cams else ["0", "1", "2"]
        self.cam_combo = ttk.Combobox(self.cam_frame, textvariable=self.cam_var,
                                      values=cam_opts, width=6, state="readonly")
        self.cam_combo.pack(side="left", padx=8)
        tk.Label(self.cam_frame, text=f"(พบ {len(cams)} กล้อง)", fg=GRAY, bg=CARD, font=("Segoe UI", 9)
                 ).pack(side="left")

        # Stream row
        self.stream_frame = tk.Frame(sf, bg=CARD)
        tk.Label(self.stream_frame, text="URL:", fg=GRAY, bg=CARD, font=FONT).pack(side="left")
        self.stream_var = tk.StringVar(value="rtsp://admin:password@192.168.1.x:554/stream")
        tk.Entry(self.stream_frame, textvariable=self.stream_var, bg="#111", fg=WHITE,
                 insertbackground=WHITE, font=FONT, bd=0, width=42
                 ).pack(side="left", padx=8, ipady=4)

        self._on_source_change()

        # ── Settings ──────────────────────────────────────────────────────────
        self._section(self.root, "SETTINGS")
        stf = tk.Frame(self.root, bg=CARD)
        stf.pack(fill="x", padx=20, pady=(0, 10))
        stf.configure(highlightbackground="#333", highlightthickness=1)

        row1 = tk.Frame(stf, bg=CARD)
        row1.pack(fill="x", padx=12, pady=8)

        self._setting(row1, "Confidence", CONF_THRESHOLD, "conf_var")
        self._setting(row1, "IoU", IOU_THRESHOLD, "iou_var")
        self._setting(row1, "Line pos (0-1)", LINE_POSITION, "line_var")
        self._setting(row1, "Stable frames", MIN_STABLE_FRAMES, "stable_var")

        row2 = tk.Frame(stf, bg=CARD)
        row2.pack(fill="x", padx=12, pady=(0, 8))
        self.save_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row2, text="บันทึกวิดีโอผลลัพธ์", variable=self.save_var,
                       bg=CARD, fg=WHITE, selectcolor="#003322",
                       activebackground=CARD, font=FONT).pack(side="left")
        tk.Label(row2, text="→", fg=GRAY, bg=CARD, font=FONT).pack(side="left", padx=4)
        self.out_var = tk.StringVar(value=OUTPUT_PATH)
        tk.Entry(row2, textvariable=self.out_var, bg="#111", fg=WHITE,
                 insertbackground=WHITE, font=FONT, bd=0, width=22
                 ).pack(side="left", ipady=3)

        # ── Big counter display ────────────────────────────────────────────────
        cf = tk.Frame(self.root, bg="#0a1a0f", bd=0)
        cf.pack(fill="x", padx=20, pady=(4, 8))
        cf.configure(highlightbackground=GREEN, highlightthickness=2)

        tk.Label(cf, text="PIGS COUNTED", font=("Segoe UI", 9, "bold"),
                 fg=GREEN, bg="#0a1a0f", letter_spacing=2).pack(pady=(10, 0))
        self.count_label = tk.Label(cf, text="0", font=("Segoe UI", 52, "bold"),
                                    fg=WHITE, bg="#0a1a0f")
        self.count_label.pack()
        self.track_label = tk.Label(cf, text="กำลังติดตาม: 0", font=("Segoe UI", 9),
                                    fg=GRAY, bg="#0a1a0f")
        self.track_label.pack(pady=(0, 10))

        # ── Buttons ───────────────────────────────────────────────────────────
        bf = tk.Frame(self.root, bg=BG)
        bf.pack(pady=6)
        self.start_btn = self._btn(bf, "เริ่มนับ", self._start, w=14)
        self.start_btn.pack(side="left", padx=6)
        self._btn(bf, "Reset", self._reset, w=10, outline=True).pack(side="left", padx=6)
        self._btn(bf, "หยุด", self._stop, w=10, outline=True).pack(side="left", padx=6)

        # ── Status bar ────────────────────────────────────────────────────────
        self.status_var = tk.StringVar(value="พร้อมใช้งาน")
        tk.Label(self.root, textvariable=self.status_var, font=("Segoe UI", 9),
                 fg=GRAY, bg=BG, anchor="w").pack(fill="x", padx=22, pady=(2, 8))

    # ── Helpers ──────────────────────────────────────────────────────────────
    def _section(self, parent, text):
        f = tk.Frame(parent, bg="#0f0f0f")
        f.pack(fill="x", padx=20, pady=(6, 2))
        tk.Label(f, text=text, font=("Segoe UI", 8, "bold"),
                 fg="#555", bg="#0f0f0f").pack(side="left")

    def _btn(self, parent, text, cmd, w=None, small=False, outline=False):
        kw = dict(text=text, command=cmd, cursor="hand2",
                  relief="flat", bd=0, font=("Segoe UI", 9 if small else 10, "bold"),
                  pady=4 if small else 7)
        if outline:
            kw.update(bg="#0f0f0f", fg="#00ff64",
                      highlightbackground="#00ff64", highlightthickness=1)
        else:
            kw.update(bg="#00ff64", fg="#000000", activebackground="#00cc50")
        if w:
            kw["width"] = w
        return tk.Button(parent, **kw)

    def _setting(self, parent, label, default, attr):
        f = tk.Frame(parent, bg="#1a1a1a")
        f.pack(side="left", padx=(0, 16))
        tk.Label(f, text=label, font=("Segoe UI", 8), fg="#666", bg="#1a1a1a").pack()
        var = tk.StringVar(value=str(default))
        setattr(self, attr, var)
        tk.Entry(f, textvariable=var, bg="#111", fg="white",
                 insertbackground="white", font=("Segoe UI", 10),
                 bd=0, width=7, justify="center").pack(ipady=4)

    def _list_cameras(self):
        """สแกนหากล้องที่ต่ออยู่ (index 0-5)"""
        found = []
        for i in range(6):
            cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
            if cap.isOpened():
                found.append(i)
                cap.release()
        return found

    def _on_source_change(self):
        src = self.source_type.get()
        self.video_frame.pack_forget()
        self.cam_frame.pack_forget()
        self.stream_frame.pack_forget()

        if src == "video":
            self.video_frame.pack(fill="x", padx=10, pady=(0, 8))
        elif src == "webcam":
            self.cam_frame.pack(fill="x", padx=10, pady=(0, 8))
        else:
            self.stream_frame.pack(fill="x", padx=10, pady=(0, 8))

    def _browse_model(self):
        p = filedialog.askopenfilename(
            title="เลือกไฟล์โมเดล",
            filetypes=[("PyTorch model", "*.pt"), ("All files", "*.*")]
        )
        if p:
            self.model_var.set(p)

    def _browse_video(self):
        p = filedialog.askopenfilename(
            title="เลือกไฟล์วิดีโอ",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")]
        )
        if p:
            self.video_var.set(p)

    # ── Actions ──────────────────────────────────────────────────────────────
    def _start(self):
        if self.detect_thread and self.detect_thread.is_alive():
            messagebox.showwarning("กำลังทำงาน", "โปรแกรมกำลังทำงานอยู่แล้วครับ")
            return

        src_type = self.source_type.get()
        if src_type == "video":
            source = self.video_var.get()
        elif src_type == "webcam":
            source = int(self.cam_var.get())
        else:
            source = self.stream_var.get()

        cfg = {
            "model":         self.model_var.get(),
            "source_type":   src_type,
            "source":        source,
            "conf":          float(self.conf_var.get()),
            "iou":           float(self.iou_var.get()),
            "line_pos":      float(self.line_var.get()),
            "stable_frames": int(self.stable_var.get()),
            "tracker":       TRACKER,
            "save_output":   self.save_var.get(),
            "output_path":   self.out_var.get(),
        }

        self.stop_event.clear()
        self.status_var.set("กำลังเริ่มต้น...")
        self.start_btn.config(state="disabled")

        self.detect_thread = threading.Thread(
            target=run_detection,
            args=(cfg, self._on_count_update, self._on_status_update, self.stop_event),
            daemon=True,
        )
        self.detect_thread.start()
        self.root.after(500, self._check_thread)

    def _check_thread(self):
        if self.detect_thread and self.detect_thread.is_alive():
            self.root.after(500, self._check_thread)
        else:
            self.start_btn.config(state="normal")

    def _stop(self):
        self.stop_event.set()
        self.status_var.set("กำลังหยุด...")

    def _reset(self):
        self.count_label.config(text="0")
        self.track_label.config(text="กำลังติดตาม: 0")

    def _on_count_update(self, count, tracking):
        self.root.after(0, lambda: self.count_label.config(text=str(count)))
        self.root.after(0, lambda: self.track_label.config(text=f"กำลังติดตาม: {tracking}"))

    def _on_status_update(self, msg):
        self.root.after(0, lambda: self.status_var.set(msg))

if __name__ == "__main__":
    root = tk.Tk()
    app  = PorkchopApp(root)
    root.mainloop()