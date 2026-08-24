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
CONF_THRESHOLD = 0.5
IOU_THRESHOLD = 0.30
MIN_STABLE_FRAMES = 4
IMG_SIZE = 512
HALF_PRECISION = False

# Tracker parameters
LOST_MEMORY_FRAMES = 120
MATCH_DIST_THRESH = 300
MATCH_SIZE_RATIO = 0.15
COLOR_SIM_THRESH = 0.50

# Zone coordinates defaults
ROI_X_PCT = 38
ROI_Y_PCT = 24
ROI_W_PCT = 44
ROI_H_PCT = 49

def get_roi_rect(frame_w, frame_h):
    rx = int(frame_w * ROI_X_PCT / 100)
    ry = int(frame_h * ROI_Y_PCT / 100)
    rw = max(1, int(frame_w * ROI_W_PCT / 100))
    rh = max(1, int(frame_h * ROI_H_PCT / 100))
    return rx, ry, rw, rh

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

def run_analysis(use_fixed_lost_tracks_logic=True):
    print(f"\n--- Running Analysis (use_fixed_lost_tracks_logic={use_fixed_lost_tracks_logic}) ---")
    model = YOLO(MODEL_PATH)
    device = 0 if torch.cuda.is_available() else "cpu"
    cap = cv2.VideoCapture(VIDEO_PATH)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    rx, ry, rw, rh = get_roi_rect(frame_w, frame_h)

    # State dictionaries
    counted_ids_strategy_a = set()  # Original (ignore starting inside)
    counted_ids_strategy_b = set()  # Count everything that ever gets inside

    zone_state_a = {}
    zone_state_b = {}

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
            frame, persist=True, tracker="botsort.yaml",
            conf=CONF_THRESHOLD, iou=IOU_THRESHOLD,
            device=device, imgsz=IMG_SIZE, half=HALF_PRECISION, verbose=False,
        )

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().numpy()
        else:
            boxes, track_ids, confs = [], [], []

        resolved_current = set()

        if use_fixed_lost_tracks_logic:
            # FIX: Identify lost tracks BEFORE processing detections in this frame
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

            # Strategy A: Original logic (ignore if first seen inside zone)
            if cid not in zone_state_a:
                if inside_now:
                    counted_ids_strategy_a.add(cid)
            else:
                was_inside = zone_state_a[cid]
                if inside_now and not was_inside:
                    counted_ids_strategy_a.add(cid)
            zone_state_a[cid] = inside_now

            # Strategy B: Count everything that is stable inside the zone
            if inside_now:
                counted_ids_strategy_b.add(cid)

            last_pos[cid] = (cx, cy, h, frame_idx)
            last_appearance[cid] = sig

        if not use_fixed_lost_tracks_logic:
            # Original bug: Identify lost tracks AFTER processing detections
            for cid in list(last_pos.keys()):
                if cid not in resolved_current and cid not in lost_tracks:
                    lost_tracks[cid] = last_pos[cid]
                    lost_appearance[cid] = last_appearance.get(cid)

        # Cleanup lost tracks
        for cid in list(lost_tracks.keys()):
            _, _, _, last_seen_frame = lost_tracks[cid]
            if frame_idx - last_seen_frame > LOST_MEMORY_FRAMES:
                del lost_tracks[cid]
                lost_appearance.pop(cid, None)

        if frame_idx % 300 == 0:
            print(f"Frame {frame_idx} | Unique raw track IDs: {len(track_frame_count)} | Strategy A count: {len(counted_ids_strategy_a)} | Strategy B count: {len(counted_ids_strategy_b)}")

    cap.release()
    print(f"--- Analysis Completed ---")
    print(f"Total processed frames: {frame_idx}")
    print(f"Total unique resolved tracker IDs: {len(track_frame_count)}")
    print(f"Strategy A (No initial-inside count) final count: {len(counted_ids_strategy_a)}")
    print(f"Strategy B (Count all inside) final count: {len(counted_ids_strategy_b)}")
    
if __name__ == "__main__":
    # Test original logic
    run_analysis(use_fixed_lost_tracks_logic=False)
    # Test fixed logic
    run_analysis(use_fixed_lost_tracks_logic=True)
