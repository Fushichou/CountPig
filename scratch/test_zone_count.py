import cv2
import numpy as np
import torch
from ultralytics import YOLO
from collections import defaultdict
import os
import sys
import math

MODEL_PATH = "D:\\CountPIG\\porkchop\\Model\\yolo26\\pigs_yolo26n.pt\\weights\\best.pt"
VIDEO_PATH = "D:\\CountPIG\\porkchop\\code\\pig-100.mp4"
IMG_SIZE = 512
HALF_PRECISION = False

# Zone coordinates defaults
ROI_X_PCT = 38
ROI_Y_PCT = 24
ROI_W_PCT = 44
ROI_H_PCT = 49

def in_zone(cx, cy, rx, ry, rw, rh):
    return rx <= cx <= rx + rw and ry <= cy <= ry + rh

def color_signature(frame, x1, y1, x2, y2):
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

def find_lost_match(cx, cy, h, sig, lost_tracks, lost_appearance, match_dist, match_size_ratio, color_sim_thresh):
    candidates = []
    for cid, (lx, ly, lh, _last_frame) in lost_tracks.items():
        if lh <= 0:
            continue
        if abs(h - lh) / lh > match_size_ratio:
            continue
        dist = math.hypot(cx - lx, cy - ly)
        if dist >= match_dist:
            continue
        sim = hist_similarity(sig, lost_appearance.get(cid))
        if sim < color_sim_thresh:
            continue
        candidates.append((sim, cid))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]

def run_evaluation(conf_thresh, iou_thresh, min_stable_frames, tracker_name, 
                   use_fixed_reid=True, count_initial_inside=False,
                   match_dist=300, match_size_ratio=0.15, color_sim_thresh=0.50):
    
    model = YOLO(MODEL_PATH)
    device = 0 if torch.cuda.is_available() else "cpu"
    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    rx = int(frame_w * ROI_X_PCT / 100)
    ry = int(frame_h * ROI_Y_PCT / 100)
    rw = max(1, int(frame_w * ROI_W_PCT / 100))
    rh = max(1, int(frame_h * ROI_H_PCT / 100))

    counted_ids = set()
    pig_count = 0
    zone_state = {}
    track_frame_count = defaultdict(int)
    
    canonical_of = {}
    last_pos = {}
    last_appearance = {}
    lost_tracks = {}
    lost_appearance = {}

    def resolve(tid):
        seen = set()
        while tid in canonical_of and tid not in seen:
            seen.add(tid)
            tid = canonical_of[tid]
        return tid

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        results = model.track(
            frame, persist=True, tracker=tracker_name,
            conf=conf_thresh, iou=iou_thresh,
            device=device, imgsz=IMG_SIZE, half=HALF_PRECISION, verbose=False,
        )

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().numpy()
        else:
            boxes, track_ids, confs = [], [], []

        resolved_current = set()

        if use_fixed_reid:
            # Bugfix: update lost tracks before processing current detections
            current_resolved = {resolve(rid) for rid in track_ids}
            for cid in list(last_pos.keys()):
                if cid not in current_resolved and cid not in lost_tracks:
                    lost_tracks[cid] = last_pos[cid]
                    lost_appearance[cid] = last_appearance.get(cid)

        for box, raw_id, conf in zip(boxes, track_ids, confs):
            x1, y1, x2, y2 = map(int, box)
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            h = y2 - y1
            sig = color_signature(frame, x1, y1, x2, y2)

            if raw_id not in canonical_of and raw_id not in track_frame_count:
                match = find_lost_match(cx, cy, h, sig, lost_tracks, lost_appearance, 
                                        match_dist, match_size_ratio, color_sim_thresh)
                if match is not None:
                    canonical_of[raw_id] = match
                    del lost_tracks[match]
                    lost_appearance.pop(match, None)

            cid = resolve(raw_id)
            resolved_current.add(cid)

            track_frame_count[cid] += 1
            is_stable = track_frame_count[cid] >= min_stable_frames

            if not is_stable:
                last_pos[cid] = (cx, cy, h, frame_idx)
                last_appearance[cid] = sig
                continue

            inside_now = in_zone(cx, cy, rx, ry, rw, rh)
            if cid not in zone_state:
                if inside_now:
                    counted_ids.add(cid)
                    if count_initial_inside:
                        pig_count += 1
            else:
                was_inside = zone_state[cid]
                if inside_now and not was_inside and cid not in counted_ids:
                    counted_ids.add(cid)
                    pig_count += 1
            
            zone_state[cid] = inside_now
            last_pos[cid] = (cx, cy, h, frame_idx)
            last_appearance[cid] = sig

        if not use_fixed_reid:
            for cid in list(last_pos.keys()):
                if cid not in resolved_current and cid not in lost_tracks:
                    lost_tracks[cid] = last_pos[cid]
                    lost_appearance[cid] = last_appearance.get(cid)

        # Cleanup lost tracks
        for cid in list(lost_tracks.keys()):
            _, _, _, last_seen_frame = lost_tracks[cid]
            if frame_idx - last_seen_frame > 120:
                del lost_tracks[cid]
                lost_appearance.pop(cid, None)

    cap.release()
    return pig_count, len(track_frame_count)

if __name__ == "__main__":
    configs = [
        # Original params + botsort, original logic
        (0.50, 0.30, 4, "botsort.yaml", False, False, "Original code (Task-32 style)"),
        # Fixed logic + botsort, original thresholds
        (0.50, 0.30, 4, "botsort.yaml", True, False, "Fixed Re-ID + botsort"),
        # Fixed logic + botsort, count_initial_inside=True
        (0.50, 0.30, 4, "botsort.yaml", True, True, "Fixed Re-ID + botsort + count initial inside"),
        # Bytetrack, original thresholds, count_initial_inside=True
        (0.50, 0.30, 4, "bytetrack.yaml", True, True, "Fixed Re-ID + bytetrack + count initial inside"),
        # Bytetrack, better thresholds (CONF=0.70, IOU=0.60), MIN_STABLE=2, count_initial_inside=True
        (0.70, 0.60, 2, "bytetrack.yaml", True, True, "Fixed Re-ID + bytetrack + CONF=0.7, IOU=0.6, MIN_STABLE=2 + count initial inside"),
        # Bytetrack, better thresholds (CONF=0.70, IOU=0.60), MIN_STABLE=2, count_initial_inside=False
        (0.70, 0.60, 2, "bytetrack.yaml", True, False, "Fixed Re-ID + bytetrack + CONF=0.7, IOU=0.6, MIN_STABLE=2 + no count initial inside"),
        # BoT-SORT, better thresholds, count_initial_inside=True
        (0.70, 0.60, 2, "botsort.yaml", True, True, "Fixed Re-ID + botsort + CONF=0.7, IOU=0.6, MIN_STABLE=2 + count initial inside"),
    ]

    for conf, iou, min_stable, tracker, use_reid, count_init, desc in configs:
        print(f"Evaluating: {desc}...")
        pig_count, total_tracks = run_evaluation(
            conf_thresh=conf, iou_thresh=iou, min_stable_frames=min_stable, tracker_name=tracker,
            use_fixed_reid=use_reid, count_initial_inside=count_init
        )
        print(f"  -> Counted Pigs: {pig_count} | Total Tracker IDs: {total_tracks}\n")
