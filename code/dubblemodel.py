import cv2
import torch
from ultralytics import YOLO
from collections import defaultdict
import argparse
import os
import time
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

MODEL_PATH = "D:\\CountPIG\\porkchop\\model\\yolo11mpigdetect.pt"
LINE_POSITION = 0.45
CONF_THRESHOLD = 0.70
IOU_THRESHOLD = 0.60
MIN_STABLE_FRAMES = 3
TRACKER = "bytetrack.yaml"
SAVE_OUTPUT = True
OUTPUT_PATH = "output_pig_count.mp4"

def draw_ui(frame, pig_count, fps, line_y, frame_w, active_ids):
    cv2.line(frame, (0, line_y), (frame_w, line_y), (0, 255, 100), 3)
    cv2.putText(frame, "COUNT LINE", (frame_w // 2 - 70, line_y - 10),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 100), 1)
    cv2.putText(frame, f"Tracking: {active_ids}", (frame_w - 200, 30),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(frame, f"FPS: {fps:.1f}", (frame_w - 200, 60),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1)
    return frame

class PorkchopApp:
    def __init__(self, root):
        self.root = root
        self.root.title("PORKCHOP — Pig Counter")
        self.root.configure(bg="#1a1a1a")
        self.root.resizable(True, True)

        self.video_path  = tk.StringVar(value="")
        self.line_pos    = tk.DoubleVar(value=LINE_POSITION)
        self.speed       = tk.DoubleVar(value=1.0)

        self.pig_count   = 0
        self.active_ids  = 0
        self.current_fps = 0.0
        self.frame_idx   = 0
        self.total_frames = 0
        self.fps_src     = 1.0
        self.running     = False
        self.paused      = False
        self._thread     = None

        self._seek_request = None
        self._seek_lock    = threading.Lock()

        self._display_frame = None
        self._frame_lock    = threading.Lock()

        self._seek_from_worker = False

        self._build_ui()
        self.root.after(30, self._refresh_canvas)

    # ─────────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        BG   = "#1a1a1a"
        CARD = "#242424"
        ACC  = "#00e676"
        TXT  = "#e0e0e0"
        MUT  = "#888888"

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        main = tk.Frame(self.root, bg=BG)
        main.grid(sticky="nsew", padx=12, pady=12)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        # ── Left ─────────────────────────────────────────────────────────────
        left = tk.Frame(main, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        canvas_frame = tk.Frame(left, bg="#000000", relief="flat", bd=2)
        canvas_frame.grid(row=0, column=0, sticky="nsew")
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(canvas_frame, bg="#000000",
                                highlightthickness=0, width=800, height=450)
        self.canvas.grid(sticky="nsew")
        self._ph_text = self.canvas.create_text(
            400, 225, text="เลือกไฟล์วิดีโอและกด  ▶  เริ่มประมวลผล",
            fill=MUT, font=("Helvetica", 14))

        # ── Timeline / seek ──────────────────────────────────────────────────
        seek_outer = tk.Frame(left, bg=BG)
        seek_outer.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        seek_outer.columnconfigure(1, weight=1)

        self.lbl_elapsed = tk.Label(seek_outer, text="0:00", bg=BG, fg=MUT,
                                    font=("Helvetica", 10), width=5, anchor="e")
        self.lbl_elapsed.grid(row=0, column=0, padx=(0, 6))

        self.timeline = tk.Canvas(seek_outer, bg="#2a2a2a", height=28,
                                  highlightthickness=0, cursor="hand2")
        self.timeline.grid(row=0, column=1, sticky="ew")
        self._tl_progress = self.timeline.create_rectangle(0, 0, 0, 28,
                                                            fill="#00e676",
                                                            outline="")
        self._tl_thumb = self.timeline.create_oval(0, 6, 16, 22,
                                                       fill="#ffffff",
                                                       outline="")
        self.timeline.bind("<ButtonPress-1>",   self._tl_press)
        self.timeline.bind("<B1-Motion>",        self._tl_drag)
        self.timeline.bind("<ButtonRelease-1>",  self._tl_release)
        self._tl_dragging = False
        self._tl_pct      = 0.0

        self.lbl_total = tk.Label(seek_outer, text="0:00", bg=BG, fg=MUT,
                                  font=("Helvetica", 10), width=5, anchor="w")
        self.lbl_total.grid(row=0, column=2, padx=(6, 0))

        # ── Right panel ───────────────────────────────────────────────────────
        right = tk.Frame(main, bg=CARD, padx=14, pady=14)
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)

        def section(title):
            tk.Label(right, text=title, bg=CARD, fg=MUT,
                     font=("Helvetica", 9, "bold")).pack(anchor="w", pady=(10, 2))
            tk.Frame(right, bg="#333333", height=1).pack(fill="x")

        count_card = tk.Frame(right, bg="#0d2b1a", pady=12, padx=12)
        count_card.pack(fill="x", pady=(0, 6))
        tk.Label(count_card, text="PIGS COUNTED", bg="#0d2b1a", fg=ACC,
                 font=("Helvetica", 10, "bold")).pack()
        self.lbl_count = tk.Label(count_card, text="0", bg="#0d2b1a",
                                  fg="#ffffff", font=("Helvetica", 52, "bold"))
        self.lbl_count.pack()

        stats_row = tk.Frame(right, bg=CARD)
        stats_row.pack(fill="x", pady=(2, 0))
        stats_row.columnconfigure((0, 1), weight=1)

        def stat_box(col, label):
            f = tk.Frame(stats_row, bg="#2a2a2a", padx=8, pady=6)
            f.grid(row=0, column=col, sticky="ew",
                   padx=(0, 4) if col == 0 else (4, 0))
            tk.Label(f, text=label, bg="#2a2a2a", fg=MUT,
                     font=("Helvetica", 8)).pack()
            lbl = tk.Label(f, text="—", bg="#2a2a2a", fg=TXT,
                           font=("Helvetica", 13, "bold"))
            lbl.pack()
            return lbl

        self.lbl_fps    = stat_box(0, "FPS")
        self.lbl_active = stat_box(1, "Tracking")

        self.lbl_progress = tk.Label(right, text="Frame: — / —",
                                     bg=CARD, fg=MUT, font=("Helvetica", 9))
        self.lbl_progress.pack(anchor="w", pady=(4, 0))

        section("ไฟล์")
        tk.Label(right, text="Video", bg=CARD, fg=MUT,
                 font=("Helvetica", 9)).pack(anchor="w", pady=(6, 1))
        vrow = tk.Frame(right, bg=CARD)
        vrow.pack(fill="x")
        vrow.columnconfigure(0, weight=1)
        self._video_entry = tk.Entry(vrow, textvariable=self.video_path,
                                     bg="#2a2a2a", fg=MUT,
                                     insertbackground=TXT, relief="flat",
                                     font=("Helvetica", 9))
        self._video_entry.grid(row=0, column=0, sticky="ew",
                               ipady=4, padx=(0, 4))
        self._ph = "ยังไม่ได้เลือกไฟล์วิดีโอ..."
        self._video_entry.insert(0, self._ph)
        self._video_entry.bind("<FocusIn>",  self._vid_focus_in)
        self._video_entry.bind("<FocusOut>", self._vid_focus_out)
        tk.Button(vrow, text="\U0001f4c2 เลือก",
                  command=self._browse_video,
                  bg="#333333", fg=TXT, activebackground="#444444",
                  activeforeground=TXT, relief="flat", cursor="hand2",
                  font=("Helvetica", 9), padx=8).grid(row=0, column=1)

        section("ตั้งค่า")

        def slider_row(label, var, from_, to, fmt="%.2f"):
            row = tk.Frame(right, bg=CARD)
            row.pack(fill="x", pady=(6, 0))
            row.columnconfigure(1, weight=1)
            tk.Label(row, text=label, bg=CARD, fg=MUT,
                     font=("Helvetica", 9), width=12, anchor="w").grid(row=0, column=0)
            ttk.Scale(row, from_=from_, to=to, orient="horizontal",
                      variable=var).grid(row=0, column=1, sticky="ew", padx=6)
            val_lbl = tk.Label(row, text=fmt % var.get(), bg=CARD, fg=TXT,
                               font=("Helvetica", 9), width=6)
            val_lbl.grid(row=0, column=2)
            var.trace_add("write", lambda *_: val_lbl.config(text=fmt % var.get()))

        slider_row("เส้นนับ (y)", self.line_pos, 0.1, 0.9)
        slider_row("ความเร็ว",   self.speed,    0.25, 4.0, "%.2f×")

        section("ควบคุม")
        ctrl = tk.Frame(right, bg=CARD)
        ctrl.pack(fill="x", pady=(8, 0))
        ctrl.columnconfigure((0, 1, 2), weight=1)

        def mkbtn(text, cmd, col, color=None):
            b = tk.Button(ctrl, text=text, command=cmd,
                          bg=color or "#333333", fg=TXT,
                          activebackground="#555555", activeforeground=TXT,
                          relief="flat", cursor="hand2",
                          font=("Helvetica", 11), pady=8)
            b.grid(row=0, column=col, sticky="ew", padx=2, pady=2)
            return b

        mkbtn("▶  เริ่ม",  self._start, 0, "#1b5e20")
        mkbtn("⏸  หยุด",   self._pause, 1)
        mkbtn("⏹  ยกเลิก", self._stop,  2, "#4a1a1a")

        self.lbl_status = tk.Label(right, text="พร้อมใช้งาน",
                                   bg=CARD, fg=MUT,
                                   font=("Helvetica", 9), wraplength=200,
                                   justify="left")
        self.lbl_status.pack(anchor="w", pady=(10, 0))

    def _tl_pct_from_x(self, x):
        w = self.timeline.winfo_width()
        return max(0.0, min(1.0, x / w if w > 0 else 0))

    def _tl_press(self, ev):
        self._tl_dragging = True
        self._tl_move(ev.x)

    def _tl_drag(self, ev):
        if self._tl_dragging:
            self._tl_move(ev.x)

    def _tl_release(self, ev):
        if self._tl_dragging:
            self._tl_move(ev.x)
            self._tl_dragging = False
            pct = self._tl_pct * 100
            with self._seek_lock:
                self._seek_request = pct

    def _tl_move(self, x):
        self._tl_pct = self._tl_pct_from_x(x)
        self._draw_timeline(self._tl_pct)

    def _draw_timeline(self, pct):
        w = self.timeline.winfo_width()
        h = 28
        fill_x = int(pct * w)
        self.timeline.coords(self._tl_progress, 0, 0, fill_x, h)
        cx = max(8, min(fill_x, w - 8))
        self.timeline.coords(self._tl_thumb, cx - 8, 6, cx + 8, 22)

    def _vid_focus_in(self, _):
        if self._video_entry.get() == self._ph:
            self._video_entry.delete(0, "end")
            self._video_entry.config(fg="#e0e0e0")

    def _vid_focus_out(self, _):
        val = self._video_entry.get().strip()
        if not val:
            self._video_entry.insert(0, self._ph)
            self._video_entry.config(fg="#888888")
            self.video_path.set("")
        else:
            self.video_path.set(val)

    def _browse_video(self):
        p = filedialog.askopenfilename(
            title="เลือกไฟล์วิดีโอ",
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All", "*.*")])
        if p:
            self.video_path.set(p)
            self._video_entry.config(fg="#e0e0e0")
            self._video_entry.delete(0, "end")
            self._video_entry.insert(0, p)

    def _start(self):
        if self.running:
            return
        vp = self.video_path.get()
        if not vp:
            messagebox.showerror("Error", "กรุณาเลือกไฟล์วิดีโอก่อน")
            return
        if not os.path.exists(vp):
            messagebox.showerror("Error", f"ไม่พบไฟล์:\n{vp}")
            return
        mp = MODEL_PATH
        if not os.path.exists(mp):
            messagebox.showerror("Error", f"ไม่พบ Model:\n{mp}")
            return
        self.pig_count = 0
        self.running   = True
        self.paused    = False
        self._set_status("กำลังโหลด model...")
        self._thread = threading.Thread(target=self._run_worker,
                                        args=(mp, vp), daemon=True)
        self._thread.start()

    def _pause(self):
        if not self.running:
            return
        self.paused = not self.paused
        self._set_status("หยุดชั่วคราว" if self.paused else "กำลังประมวลผล...")

    def _stop(self):
        self.running = False
        self.paused  = False
        self._set_status("หยุดแล้ว")

    def _set_status(self, msg):
        self.lbl_status.config(text=msg)

    # ─────────────────────────────────────────────────────────────────────────
    def _reset_tracking_state(self, counted_ids, last_y, track_frame_count):
        """รีเซ็ต state การ tracking ทั้งหมด (ใช้ตอน seek / เริ่มใหม่)"""
        counted_ids.clear()
        last_y.clear()
        track_frame_count.clear()
        self.pig_count = 0

    def _run_worker(self, model_path, video_path):
        model  = YOLO(model_path)
        device = 0 if torch.cuda.is_available() else "cpu"

        cap = cv2.VideoCapture(video_path)
        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps_src      = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = None
        if SAVE_OUTPUT:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, self.fps_src,
                                     (frame_w, frame_h))

        # ── ตัวแปร tracking state ──────────────────────────────────────────
        counted_ids       = set()          # ID หมูที่ข้ามเส้นไปแล้ว (นับแล้ว)
        last_y            = {}             # ตำแหน่ง cy ล่าสุดของแต่ละ ID (อัพเดตทุกเฟรม)
        track_frame_count = defaultdict(int)

        self.pig_count = 0
        self.frame_idx = 0
        prev_time      = time.time()
        self._set_status("กำลังประมวลผล...")

        while cap.isOpened() and self.running:

            # ── Pause loop ─────────────────────────────────────────────────
            while self.paused and self.running:
                with self._seek_lock:
                    req = self._seek_request
                    self._seek_request = None
                if req is not None:
                    target = int(req / 100 * self.total_frames)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                    self.frame_idx = target
                    self._reset_tracking_state(counted_ids, last_y, track_frame_count)
                time.sleep(0.05)

            # ── Seek request (while playing) ───────────────────────────────
            with self._seek_lock:
                req = self._seek_request
                self._seek_request = None
            if req is not None:
                target = int(req / 100 * self.total_frames)
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                self.frame_idx = target
                self._reset_tracking_state(counted_ids, last_y, track_frame_count)

            ret, frame = cap.read()
            if not ret:
                break

            self.frame_idx += 1

            if self.total_frames > 0:
                self._tl_pct = self.frame_idx / self.total_frames
                self._seek_from_worker = True

            line_y = int(frame_h * self.line_pos.get())

            results = model.track(
                frame,
                persist=True,
                tracker=TRACKER,
                conf=CONF_THRESHOLD,
                iou=IOU_THRESHOLD,
                device=device,
                verbose=False,
            )

            self.active_ids = 0

            if results[0].boxes.id is not None:
                boxes     = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                confs     = results[0].boxes.conf.cpu().numpy()
                self.active_ids = len(track_ids)

                for box, track_id, conf in zip(boxes, track_ids, confs):
                    x1, y1, x2, y2 = map(int, box)
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)

                    track_frame_count[track_id] += 1

                    # ── [FIX] อัพเดตตำแหน่งทุกเฟรม ก่อน stability check ──
                    # เพื่อให้เมื่อหมูผ่านช่วง unstable แล้ว last_y มีค่า
                    # ที่ accurate แทนที่จะเป็น None หรือค่าเก่า
                    prev_cy = last_y.get(track_id)   # None ถ้ายังไม่เคยเห็น
                    last_y[track_id] = cy             # บันทึกตำแหน่งปัจจุบันเสมอ

                    # กรองเฉพาะ track ที่ stable แล้วเท่านั้น
                    if track_frame_count[track_id] < MIN_STABLE_FRAMES:
                        # วาด bounding box สีเทาให้รู้ว่ายังไม่ stable
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (120, 120, 120), 1)
                        continue

                    #ตรวจจับการข้ามเส้น
                    if prev_cy is not None:
                        if prev_cy > line_y >= cy: 
                            if track_id not in counted_ids:
                                counted_ids.add(track_id)
                                self.pig_count += 1
                    # > ล่างขึ้นบน นับ แล้วบนลงล่าง ลบออก / แต่ถ้า < บนลงล่าง นับ แล้วล่างขึ้นบน ลบออก
                        # 2. เดินย้อนกลับลงล่างข้ามเส้น (Top → Bottom) ← หักลบ
                        elif prev_cy < line_y <= cy:
                            if track_id in counted_ids:
                                counted_ids.discard(track_id)
                                self.pig_count = max(0, self.pig_count - 1)

                    # สี: นับแล้ว = ส้ม/เหลือง | ยังไม่นับ = น้ำเงิน
                    color = (0, 200, 255) if track_id in counted_ids else (255, 180, 0)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    lbl = f"pig #{track_id}  {conf:.2f}"
                    (lw, lh), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
                    cv2.rectangle(frame, (x1, y1-lh-8), (x1+lw+4, y1), color, -1)
                    cv2.putText(frame, lbl, (x1+2, y1-4),
                                cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 0), 1)
                    cv2.circle(frame, (cx, cy), 4, color, -1)

            now = time.time()
            self.current_fps = 1.0 / (now - prev_time + 1e-9)
            prev_time = now

            frame = draw_ui(frame, self.pig_count, self.current_fps,
                            line_y, frame_w, self.active_ids)

            with self._frame_lock:
                self._display_frame = frame.copy()

            if writer:
                writer.write(frame)

            speed = max(0.1, self.speed.get())
            delay = 1.0 / (self.fps_src * speed)
            processing_time = time.time() - now
            time.sleep(max(0.001, delay - processing_time))

        cap.release()
        if writer:
            writer.release()
        self.running = False
        self._set_status(
            f"เสร็จสิ้น — นับได้ {self.pig_count} ตัว"
            + (f"\nบันทึก: {OUTPUT_PATH}" if SAVE_OUTPUT else "")
        )

    def _refresh_canvas(self):
        with self._frame_lock:
            frame = self._display_frame

        if frame is not None:
            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw < 10:
                cw, ch = 800, 450
            h, w = frame.shape[:2]
            scale = min(cw / w, ch / h)
            nw, nh = int(w * scale), int(h * scale)
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR)
            photo = ImageTk.PhotoImage(img)
            self.canvas.config(width=nw, height=nh)
            self.canvas.delete("all")
            self.canvas.create_image(nw//2, nh//2, anchor="center", image=photo)
            self.canvas._photo = photo

        self.lbl_count.config(text=str(self.pig_count))
        self.lbl_fps.config(text=f"{self.current_fps:.1f}")
        self.lbl_active.config(text=str(self.active_ids))

        if self.total_frames > 0:
            self.lbl_progress.config(
                text=f"Frame: {self.frame_idx} / {self.total_frames} "
                     f"({self.frame_idx/self.total_frames*100:.1f}%)")
            elapsed = self.frame_idx / self.fps_src
            total_s = self.total_frames / self.fps_src
            self.lbl_elapsed.config(text=self._fmt(elapsed))
            self.lbl_total.config(text=self._fmt(total_s))

            if self._seek_from_worker and not self._tl_dragging:
                self._draw_timeline(self._tl_pct)
                self._seek_from_worker = False

        self.root.after(30, self._refresh_canvas)

    @staticmethod
    def _fmt(s):
        if not s or s != s:
            return "0:00"
        m, sec = int(s) // 60, int(s) % 60
        return f"{m}:{sec:02d}"

def main():
    parser = argparse.ArgumentParser(description="PORKCHOP — Pig Counter")
    parser.add_argument("--video", type=str, default="")
    parser.add_argument("--line",  type=float, default=LINE_POSITION)
    args = parser.parse_args()

    root = tk.Tk()
    app  = PorkchopApp(root)
    if args.video:
        app.video_path.set(args.video)
        app._video_entry.delete(0, "end")
        app._video_entry.insert(0, args.video)
        app._video_entry.config(fg="#e0e0e0")
    app.line_pos.set(args.line)
    root.mainloop()

if __name__ == "__main__":
    main()