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

# --- 🎯 การตั้งค่าความเสถียรระดับร่างทอง (คลายเกณฑ์เพื่อคุมยอดนับให้อยู่ 95-100 ตัว) ---
CONF_THRESHOLD = 0.45       # คลายเพื่อให้เก็บหมูจังหวะหัวโผล่หรือโดนบังได้ไว
IOU_THRESHOLD = 0.55        # เคลียร์กล่องที่ซ้อนทับซ้ำซ้อนบนตัวหมูตัวเดียวกัน
MIN_STABLE_FRAMES = 2       # ยอมให้อนุมัติสิทธิ์นับได้ไวขึ้น ไม่ต้องรอถึง 7 เฟรมจนหมูเดินหลุด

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

# --- Track-ID correction (เปลี่ยนเป็นอิงระยะพิกัดเชิงพื้นที่ล้วนๆ ไม่สนใจสีผิว) ---
LOST_MEMORY_FRAMES = 45      # ความจำสั้นลง (ประมาณ 1.5 วินาที) ป้องกันการดึง ID หมูตัวอดีตที่ผ่านไปแล้วมาสวมสิทธิ์
MATCH_DIST_THRESH  = 180     # รัศมีการตามหาตัวเดิมที่กระชับ ไม่ให้ไปแย่ง ID หมูตัวอื่นที่เพิ่งเข้ากล้อง
MATCH_SIZE_RATIO   = 0.30     # ขนาดกล่องยืดหยุ่นจังหวะหมูอ้วนผอมตอนเบียด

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
    overlay = frame.copy()
    cv2.rectangle(overlay, (15, 15), (165, 75), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (15, 15), (165, 75), (80, 80, 80), 1)

    cv2.putText(frame, f"PIGS: {pig_count}", (25, 42), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 150), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS : {fps:.1f}", (25, 63), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1, cv2.LINE_AA)
    return frame


def find_lost_match_by_distance(cx, cy, h, lost_tracks):
    """
    กู้คืน ID โดยอิงพิกัดระยะห่าง (Distance) และขนาดกล่องเท่านั้น 
    ไม่ใช้ฮิสโตแกรมสีผิว (Color Histogram) เพื่อแก้ปัญหาหมูขาวหน้าตาเหมือนกันแล้วสวมสิทธิ์มั่ว
    """
    best_cid = None
    min_dist = float('inf')
    
    for cid, (lx, ly, lh, _last_frame) in lost_tracks.items():
        if lh <= 0:
            continue
        # ตรวจสอบขนาดกล่องยืดหดไม่เกินเกณฑ์
        if abs(h - lh) / lh > MATCH_SIZE_RATIO:
            continue
        # คำนวณระยะห่าง
        dist = math.hypot(cx - lx, cy - ly)
        if dist >= MATCH_DIST_THRESH:
            continue
            
        if dist < min_dist:
            min_dist = dist
            best_cid = cid
            
    return best_cid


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
    return rx, ry, min(rw, frame_w - rx), min(rh, frame_h - ry)


def create_controls():
    noop = lambda x: None
    cv2.createTrackbar("Bright", CONTROLS_WINDOW, BRIGHTNESS_DEFAULT + 100, 200, noop)
    cv2.createTrackbar("Contrast", CONTROLS_WINDOW, CONTRAST_DEFAULT, 300, noop)
    cv2.createTrackbar("Sharp", CONTROLS_WINDOW, SHARPNESS_DEFAULT * 2, 10, noop)
    cv2.createTrackbar("Hue", CONTROLS_WINDOW, HUE_DEFAULT + 180, 360, noop)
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
    print(f"  PORKCHOP — Pure Zone Counter [Stabilized Edition]")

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

    # --- โครงสร้างพื้นที่และประวัติแบบดั้งเดิมของคุณ --------------------------------------
    counted_ids = set()
    pig_count = 0
    track_frame_count = defaultdict(int)

    canonical_of = {}
    last_pos     = {}
    lost_tracks  = {}
    was_inside_zone = defaultdict(bool) # บันทึกว่าอดีต ID นี้เคยอยู่ใน Zone หรือไม่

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
        if not ret: break
        frame_idx += 1

        controls = read_controls(SHOW_WINDOW)
        frame = enhance_frame(frame, controls["brightness"], controls["contrast"], controls["sharpness"], controls["hue"])

        rx, ry, rw, rh = get_roi_rect(frame_w, frame_h, controls["roi_x"], controls["roi_y"], controls["roi_w"], controls["roi_h"])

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

                # 🛠️ [FIX LOGIC BUG 1] บันทึกกลุ่ม ID ที่หายไปให้เสร็จสิ้นก่อนเริ่มตรวจจับกล่องเฟรมปัจจุบัน
                current_resolved_pre = {resolve(rid) for rid in track_ids}
                for cid in list(last_pos.keys()):
                    if cid not in current_resolved_pre and cid not in lost_tracks:
                        lost_tracks[cid] = last_pos[cid]

                for box, raw_id, conf in zip(boxes, track_ids, confs):
                    x1, y1, x2, y2 = map(int, box)
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    h  = y2 - y1

                    # กู้คืน ID เก่าแบบอิงพิกัดเชิงพื้นที่ (Spatial Only)
                    if raw_id not in canonical_of and raw_id not in track_frame_count:
                        match = find_lost_match_by_distance(cx, cy, h, lost_tracks)
                        if match is not None:
                            canonical_of[raw_id] = match
                            del lost_tracks[match]

                    cid = resolve(raw_id)
                    resolved_current.add(cid)

                    track_frame_count[cid] += 1
                    if track_frame_count[cid] < MIN_STABLE_FRAMES:
                        last_pos[cid] = (cx, cy, h, frame_idx)
                        continue

                    # --- ลอจิกการนับอิงพื้นที่ (Pure Zone Counting) ---
                    # เช็กว่าจุดศูนย์กลางตัวหมูอยู่ในกล่อง ROI หรือไม่
                    inside_now = (rx <= cx <= rx + rw) and (ry <= cy <= ry + rh)
                    was_inside = was_inside_zone[cid]

                    # เงื่อนไขการนับ: เพิ่งเดินก้าวเข้ามาในกล่อง ROI เฟรมนี้ และยังไม่เคยถูกนับมาก่อน
                    if inside_now and not was_inside and cid not in counted_ids:
                        counted_ids.add(cid)
                        pig_count += 1
                        print(f"Pig #{pig_count} counted! (id={cid}, frame={frame_idx})")

                    was_inside_zone[cid] = inside_now
                    last_pos[cid] = (cx, cy, h, frame_idx)
                    drawn_boxes.append((x1, y1, x2, y2, cid, conf))

                active_ids = len(resolved_current)

            # ล้างประวัติ ID ที่หายไปเกินเวลาหน่วง (LOST_MEMORY_FRAMES)
            for cid in list(lost_tracks.keys()):
                _, _, _, last_seen_frame = lost_tracks[cid]
                if frame_idx - last_seen_frame > LOST_MEMORY_FRAMES:
                    del lost_tracks[cid]
                    was_inside_zone.pop(cid, None)

            last_drawn_boxes = drawn_boxes
            last_active_ids = active_ids

        # วาดกล่อง Bounding Box บนจอ
        for (x1, y1, x2, y2, cid, conf) in drawn_boxes:
            color = (0, 255, 0) if cid in counted_ids else (0, 165, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"ID:{cid} ({conf:.2f})", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # วาดพื้นที่ตรวจจับ (Zone ROI) สีขาวบาง
        cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (255, 255, 255), 1)

        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        frame = draw_ui(frame, pig_count, fps, active_ids)

        if frame_idx % 30 == 0:
            pct = frame_idx / total_frames * 100 if total_frames > 0 else 0
            avg_fps = 30 / (now - window_start_time + 1e-9)
            window_start_time = now
            print(f"  Frame {frame_idx}/{total_frames} ({pct:.1f}%) | Counted: {pig_count} | Avg FPS: {avg_fps:.1f}")

        if writer: writer.write(frame)
        if SHOW_WINDOW:
            cv2.imshow(VIDEO_WINDOW, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"): break

    cap.release()
    if writer: writer.release()
    cv2.destroyAllWindows()
    print(f"FINAL COUNT: {pig_count} pigs")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PORKCHOP — Pure Zone Counter")
    parser.add_argument("--model", type=str, default=MODEL_PATH)
    parser.add_argument("--video", type=str, default=VIDEO_PATH)
    args = parser.parse_args()
    run(args.model, args.video)