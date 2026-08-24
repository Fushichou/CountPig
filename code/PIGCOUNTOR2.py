import cv2
import numpy as np
import torch
from ultralytics import YOLO
from collections import defaultdict
import argparse
import os
import sys
import math

MODEL_PATH = "D:\\CountPIG\\porkchop\\Model\\yolo26\\pigs_yolo26n.pt\\weights\\best.pt"
VIDEO_PATH = "D:\\CountPIG\\porkchop\\code\\pig-100.mp4"
CONF_THRESHOLD = 0.5
IOU_THRESHOLD = 0.55
MIN_STABLE_FRAMES = 2

# --- Performance -------------------------------------------------------------
IMG_SIZE = 512          
HALF_PRECISION = False  
PROCESS_EVERY_N = 1     

# --- Tracker ---------------------------------------------------------------
TRACKER = "botsort.yaml"

SAVE_OUTPUT = True
OUTPUT_PATH = "output_pig_count.mp4"
SHOW_WINDOW = True          
VIDEO_WINDOW = "PORKCHOP Vision Pro (press Q to quit)"
CONTROLS_WINDOW = VIDEO_WINDOW   

# --- Track-ID correction ---------------------------------------------------
LOST_MEMORY_FRAMES = 120     #เฟรมที่อนุญาตให้วัตถุหายไปก่อนจะลบ Track-ID ออกจากหน่วยความจำ
MATCH_DIST_THRESH  = 300   #รัศมีการจับคู่ตำแหน่ง (pixel) ของวัตถุที่หายไปกับวัตถุใหม่
MATCH_SIZE_RATIO   = 0.25   #ขนาดตัวไม่ควรต่างกันเกิน 20% ของความสูงของวัตถุเดิม
COLOR_SIM_THRESH   = 0.45

# --- Counting zone defaults -------------------------------------------------
ROI_X_PCT_DEFAULT = 38      
ROI_Y_PCT_DEFAULT = 24      
ROI_W_PCT_DEFAULT = 44      
ROI_H_PCT_DEFAULT = 49      

# --- Image enhancement defaults ---------------------------------------------
BRIGHTNESS_DEFAULT = 0      
CONTRAST_DEFAULT   = 100    
SHARPNESS_DEFAULT  = 0      
HUE_DEFAULT        = 0      


def draw_ui(frame, pig_count, fps, active_ids):
    """แผงควบคุมขนาดจิ๋ว (Mini HUD) แสดงผลเฉพาะจำนวนหมูและ FPS ตามรีเควส"""
    overlay = frame.copy()
    # หดขนาดกล่องลงเหลือขนาดกะทัดรัด (160x75) ไม่รบกวนสายตา
    cv2.rectangle(overlay, (15, 15), (165, 75), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (15, 15), (165, 75), (80, 80, 80), 1)

    # แสดงแค่ข้อมูลหลักด้วยฟอนต์คมชัดสูง
    cv2.putText(frame, f"PIGS: {pig_count}", (25, 42), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 150), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS : {fps:.1f}", (25, 63), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    return frame


def color_signature(frame, x1, y1, x2, y2):
    """Spatial Color Histogram: แบ่งครึ่งตัววิเคราะห์โครงสร้างสี"""
    h_img, w_img = frame.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w_img, x2), min(h_img, y2)
    if x2c <= x1c or y2c <= y1c:
        return None
    
    crop = frame[y1c:y2c, x1c:x2c]
    h, w = crop.shape[:2]
    if h < 4 or w < 4:
        return None
        
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    top_half = hsv[0:h//2, :]
    bot_half = hsv[h//2:, :]
    
    hist_top = cv2.calcHist([top_half], [0, 1], None, [8, 8], [0, 180, 0, 256])
    hist_bot = cv2.calcHist([bot_half], [0, 1], None, [8, 8], [0, 180, 0, 256])
    
    cv2.normalize(hist_top, hist_top, 0, 1, cv2.NORM_MINMAX)
    cv2.normalize(hist_bot, hist_bot, 0, 1, cv2.NORM_MINMAX)
    return (hist_top, hist_bot)


def hist_similarity(sig_a, sig_b):
    if sig_a is None or sig_b is None:
        return 0.0
    sim_top = cv2.compareHist(sig_a[0], sig_b[0], cv2.HISTCMP_CORREL)
    sim_bottom = cv2.compareHist(sig_a[1], sig_b[1], cv2.HISTCMP_CORREL)
    return (sim_top + sim_bottom) / 2.0


def find_lost_match(cx, cy, h, sig, lost_tracks, lost_appearance):
    candidates = []
    for cid, (lx, ly, lh, _last_frame) in lost_tracks.items():
        if lh <= 0:
            continue
        if abs(h - lh) / lh > MATCH_SIZE_RATIO:
            continue
        dist = math.hypot(cx - lx, cy - ly)
        if dist >= MATCH_DIST_THRESH:
            continue
        sim = hist_similarity(sig, lost_appearance.get(cid))
        if sim < COLOR_SIM_THRESH:
            continue
        candidates.append((sim, cid))
    if not candidates:
        return None
    candidates.sort(reverse=True)  
    return candidates[0][1]


def enhance_frame(frame, brightness, contrast_pct, sharpness, hue_shift):
    alpha = contrast_pct / 100.0
    out = cv2.convertScaleAbs(frame, alpha=alpha, beta=brightness)

    if hue_shift:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + hue_shift) % 180
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if sharpness > 0:
        blurred = cv2.GaussianBlur(out, (0, 0), sigmaX=3)
        out = cv2.addWeighted(out, 1 + sharpness * 0.3, blurred, -sharpness * 0.3, 0)
    return out


def get_roi_rect(frame_w, frame_h, x_pct, y_pct, w_pct, h_pct):
    rx = int(frame_w * x_pct / 100)
    ry = int(frame_h * y_pct / 100)
    rw = max(1, int(frame_w * w_pct / 100))
    rh = max(1, int(frame_h * h_pct / 100))
    rx = min(rx, frame_w - 1)
    ry = min(ry, frame_h - 1)
    rw = min(rw, frame_w - rx)
    rh = min(rh, frame_h - ry)
    return rx, ry, rw, rh


def in_zone(cx, cy, rx, ry, rw, rh):
    return rx <= cx <= rx + rw and ry <= cy <= ry + rh


def create_controls():
    """ใช้ชื่อตัวแปรที่สั้น กระชับ ไร้สัญลักษณ์พิเศษ เพื่อบังคับให้ OpenCV แสดงผลชื่อเต็มคำ"""
    noop = lambda x: None
    # ชื่อกลุ่มปรับรูปภาพ
    cv2.createTrackbar("Bright", CONTROLS_WINDOW, BRIGHTNESS_DEFAULT + 100, 200, noop)
    cv2.createTrackbar("Contrast", CONTROLS_WINDOW, CONTRAST_DEFAULT, 300, noop)
    cv2.createTrackbar("Sharp", CONTROLS_WINDOW, SHARPNESS_DEFAULT * 2, 10, noop)
    cv2.createTrackbar("Hue", CONTROLS_WINDOW, HUE_DEFAULT + 180, 360, noop)
    # ชื่อกลุ่มปรับแต่งโซน
    cv2.createTrackbar("Zone X", CONTROLS_WINDOW, ROI_X_PCT_DEFAULT, 100, noop)
    cv2.createTrackbar("Zone Y", CONTROLS_WINDOW, ROI_Y_PCT_DEFAULT, 100, noop)
    cv2.createTrackbar("Zone W", CONTROLS_WINDOW, ROI_W_PCT_DEFAULT, 100, noop)
    cv2.createTrackbar("Zone H", CONTROLS_WINDOW, ROI_H_PCT_DEFAULT, 100, noop)
    return True


def read_controls(show_window):
    if not show_window:
        return {
            "brightness": BRIGHTNESS_DEFAULT, "contrast": CONTRAST_DEFAULT,
            "sharpness": SHARPNESS_DEFAULT, "hue": HUE_DEFAULT,
            "roi_x": ROI_X_PCT_DEFAULT, "roi_y": ROI_Y_PCT_DEFAULT,
            "roi_w": ROI_W_PCT_DEFAULT, "roi_h": ROI_H_PCT_DEFAULT,
        }
    return {
        "brightness": cv2.getTrackbarPos("Bright", CONTROLS_WINDOW) - 100,
        "contrast": cv2.getTrackbarPos("Contrast", CONTROLS_WINDOW),
        "sharpness": cv2.getTrackbarPos("Sharp", CONTROLS_WINDOW) / 2.0,
        "hue": cv2.getTrackbarPos("Hue", CONTROLS_WINDOW) - 180,
        "roi_x": cv2.getTrackbarPos("Zone X", CONTROLS_WINDOW),
        "roi_y": cv2.getTrackbarPos("Zone Y", CONTROLS_WINDOW),
        "roi_w": max(1, cv2.getTrackbarPos("Zone W", CONTROLS_WINDOW)),
        "roi_h": max(1, cv2.getTrackbarPos("Zone H", CONTROLS_WINDOW)),
    }


def run(model_path, video_path, tracker_override=None, imgsz_override=None):
    global SHOW_WINDOW
    tracker = tracker_override or TRACKER
    imgsz = imgsz_override or IMG_SIZE
    print(f"  PORKCHOP — Pig Counter (UI Compact Edition)")

    if not os.path.exists(model_path) or not os.path.exists(video_path):
        print("Model or Video path error.")
        sys.exit(1)

    model = YOLO(model_path)
    device = 0 if torch.cuda.is_available() else "cpu"

    cap = cv2.VideoCapture(video_path)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = None
    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps_src, (frame_w, frame_h))

    if SHOW_WINDOW:
        try:
            cv2.namedWindow(VIDEO_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(VIDEO_WINDOW, max(520, frame_w), frame_h + 280)
            create_controls()
        except cv2.error:
            SHOW_WINDOW = False

    counted_ids   = set()
    pig_count     = 0
    zone_state    = {}    
    track_frame_count = defaultdict(int)

    canonical_of = {}
    last_pos     = {}
    last_appearance = {}   
    lost_tracks  = {}
    lost_appearance = {}   

    def resolve(tid):
        seen = set()
        while tid in canonical_of and tid not in seen:
            seen.add(tid)
            tid = canonical_of[tid]
        return tid

    import time
    prev_time = time.time()
    window_start_time = prev_time
    frame_idx = 0
    last_drawn_boxes = []
    last_active_ids = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        controls = read_controls(SHOW_WINDOW)
        frame = enhance_frame(frame, controls["brightness"], controls["contrast"],
                               controls["sharpness"], controls["hue"])

        rx, ry, rw, rh = get_roi_rect(frame_w, frame_h,
                                       controls["roi_x"], controls["roi_y"],
                                       controls["roi_w"], controls["roi_h"])

        should_infer = PROCESS_EVERY_N <= 1 or (frame_idx % PROCESS_EVERY_N == 1)
        active_ids = last_active_ids
        drawn_boxes = last_drawn_boxes

        if should_infer:
            results = model.track(
                frame, persist=True, tracker=tracker,
                conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
                device=device, imgsz=imgsz, half=HALF_PRECISION, verbose=False,
            )

            active_ids = 0
            resolved_current = set()
            drawn_boxes = []

            if results[0].boxes.id is not None:
                boxes     = results[0].boxes.xyxy.cpu().numpy()
                track_ids = results[0].boxes.id.int().cpu().tolist()
                confs     = results[0].boxes.conf.cpu().numpy()

                for box, raw_id, conf in zip(boxes, track_ids, confs):
                    x1, y1, x2, y2 = map(int, box)
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    h  = y2 - y1
                    sig = color_signature(frame, x1, y1, x2, y2)

                    if raw_id not in canonical_of and raw_id not in track_frame_count:
                        match = find_lost_match(cx, cy, h, sig, lost_tracks, lost_appearance)
                        if match is not None:
                            canonical_of[raw_id] = match
                            del lost_tracks[match]
                            lost_appearance.pop(match, None)

                    cid = resolve(raw_id)
                    resolved_current.add(cid)

                    track_frame_count[cid] += 1
                    is_stable = track_frame_count[cid] >= MIN_STABLE_FRAMES

                    if not is_stable:
                        last_pos[cid] = (cx, cy, h, frame_idx)
                        last_appearance[cid] = sig
                        continue

                    inside_now = in_zone(cx, cy, rx, ry, rw, rh)
                    if cid not in zone_state:
                        if inside_now:
                            counted_ids.add(cid)
                    else:
                        was_inside = zone_state[cid]
                        if inside_now and not was_inside and cid not in counted_ids:
                            counted_ids.add(cid)
                            pig_count += 1
                            print(f"Pig #{pig_count} counted! (id={cid}, frame={frame_idx})")
                    zone_state[cid] = inside_now
                    last_pos[cid] = (cx, cy, h, frame_idx)
                    last_appearance[cid] = sig

                    drawn_boxes.append((x1, y1, x2, y2, cid, conf))

                active_ids = len(resolved_current)

            for cid in list(last_pos.keys()):
                if cid not in resolved_current and cid not in lost_tracks:
                    lost_tracks[cid] = last_pos[cid]
                    lost_appearance[cid] = last_appearance.get(cid)
            for cid in list(lost_tracks.keys()):
                _, _, _, last_seen_frame = lost_tracks[cid]
                if frame_idx - last_seen_frame > LOST_MEMORY_FRAMES:
                    del lost_tracks[cid]
                    lost_appearance.pop(cid, None)

            last_drawn_boxes = drawn_boxes
            last_active_ids = active_ids

        # ── วาดกล่อง Bounding Box บางเฉียบ คลีนตา ─────────────────
        for (x1, y1, x2, y2, cid, conf) in drawn_boxes:
            color = (0, 200, 255) if cid in counted_ids else (255, 180, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1) 
            
            label = f"pig #{cid} {conf:.2f}"
            (lw, lh_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.42, 1)
            cv2.rectangle(frame, (x1, y1 - lh_txt - 6), (x1 + lw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 3),
                        cv2.FONT_HERSHEY_DUPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 3, color, -1)

        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        # ── วาดพื้นที่ COUNT ZONE ───────────────────
        zone_overlay = frame.copy()
        cv2.rectangle(zone_overlay, (rx, ry), (rx + rw, ry + rh), (0, 255, 100), -1)
        cv2.addWeighted(zone_overlay, 0.06, frame, 0.94, 0, frame) 
        
        cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 255, 100), 1)
        bracket_len = 15
        cv2.line(frame, (rx, ry), (rx + bracket_len, ry), (0, 255, 100), 2)
        cv2.line(frame, (rx, ry), (rx, ry + bracket_len), (0, 255, 100), 2)
        cv2.line(frame, (rx + rw, ry), (rx + rw - bracket_len, ry), (0, 255, 100), 2)
        cv2.line(frame, (rx + rw, ry), (rx + rw, ry + bracket_len), (0, 255, 100), 2)
        cv2.line(frame, (rx, ry + rh), (rx + bracket_len, ry + rh), (0, 255, 100), 2)
        cv2.line(frame, (rx, ry + rh), (rx, ry + rh - bracket_len), (0, 255, 100), 2)
        cv2.line(frame, (rx + rw, ry + rh), (rx + rw - bracket_len, ry + rh), (0, 255, 100), 2)
        cv2.line(frame, (rx + rw, ry + rh), (rx + rw, ry + rh - bracket_len), (0, 255, 100), 2)

        cv2.putText(frame, "ACTIVE SCANNING ZONE", (rx + 8, max(20, ry - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 100), 1, cv2.LINE_AA)

        # วาดแผงหน้าจอมินิ HUD
        frame = draw_ui(frame, pig_count, fps, active_ids)

        if frame_idx % 30 == 0:
            pct = frame_idx / total_frames * 100 if total_frames > 0 else 0
            avg_fps = 30 / (now - window_start_time + 1e-9)
            window_start_time = now
            print(f"  Frame {frame_idx}/{total_frames} ({pct:.1f}%) | Counted: {pig_count} | Avg FPS: {avg_fps:.1f}")

        if writer:
            writer.write(frame)

        if SHOW_WINDOW:
            try:
                cv2.imshow(VIDEO_WINDOW, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error:
                SHOW_WINDOW = False

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"FINAL COUNT: {pig_count} pigs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PORKCHOP — Pig Counter")
    parser.add_argument("--model", type=str, default=MODEL_PATH)
    parser.add_argument("--video", type=str, default=VIDEO_PATH)
    parser.add_argument("--tracker", type=str, default=None)
    parser.add_argument("--no-reid", action="store_true")
    parser.add_argument("--imgsz", type=int, default=None)
    args = parser.parse_args()

    tracker_override = "botsort.yaml" if args.no_reid else args.tracker
    run(args.model, args.video, tracker_override=tracker_override, imgsz_override=args.imgsz)