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
# For the GTX 750 / 30fps target, use your nano ('n') trained weight above.
# Swap to a bigger one for offline/accuracy runs where speed isn't critical:
#MODEL_PATH = "D:\\CountPIG\\porkchop\\Model\\yolo26\\pigs_yolo26m.pt\\weights\\best.pt"
VIDEO_PATH = "D:\\CountPIG\\porkchop\\code\\pig-100.mp4"
CONF_THRESHOLD = 0.50
IOU_THRESHOLD = 0.60
MIN_STABLE_FRAMES = 3

# --- Performance -------------------------------------------------------------
# With ReID set to model: auto (below), the main remaining costs are the
# detector's own inference size/model and how often you run it per frame.
IMG_SIZE = 512          # detector inference resolution. Lower = faster, less accurate.
                        # Must be a multiple of 32.
HALF_PRECISION = False  # fp16 inference. Leave False on GTX 750 (Maxwell) - it has no
                        # real fp16 throughput and can end up SLOWER. Safe to try True
                        # on Pascal/Turing/Ampere+ GPUs (GTX 1660 and newer, RTX cards).
PROCESS_EVERY_N = 1     # 1 = run detection+tracking every frame. Raise to 2/3 only if
                        # still too slow - skipped frames just redraw the last known
                        # boxes (counting only happens on frames that actually ran
                        # detection, so accuracy isn't affected, only on-screen smoothness).

# --- Tracker ---------------------------------------------------------------
# ByteTrack by default. Measured on RTX 4050 with pig-100.mp4 (dense pen):
#   botsort_reid.yaml (model: auto): 8-36 fps, drops hardest exactly when
#     many pigs are in frame at once - ReID computes a full embedding-distance
#     matrix between every active track and every detection each frame, so
#     its cost scales with pig density, not just detector size.
#   bytetrack.yaml: steady 30-60 fps regardless of how many pigs are on screen.
# Since the 30fps floor has to hold during the crowded moments that matter
# most for counting, ByteTrack is the right default here. The position/size
# ID-correction below plus the zone-entry-transition check still guard
# against double-counting from ID switches even without appearance matching.
#
# To A/B this yourself without editing the file: `python PIgCountor.py --no-reid`
# vs default, or `--tracker <path>` for anything else.
TRACKER = "botsort.yaml"

SAVE_OUTPUT = True
OUTPUT_PATH = "output_pig_count.mp4"
SHOW_WINDOW = True          # set False if running headless / no GUI cv2 build
VIDEO_WINDOW = "Pig Counter (press Q to quit)"
CONTROLS_WINDOW = VIDEO_WINDOW   # trackbars live on the same window as the video now

# --- Track-ID correction (paper section 3.4 "spatial state correction") ----
# Position/size only (no appearance) - kept intentionally strict now, since
# in a crowded pen with many similar pigs close together, a loose match here
# can merge two DIFFERENT pigs and make one inherit the other's "already
# counted" status before it ever really entered the zone.
LOST_MEMORY_FRAMES = 15     # how many frames to remember a lost pig (~0.5s @30fps)
MATCH_DIST_THRESH  = 40     # px, max center-to-center distance to re-attach an ID
MATCH_SIZE_RATIO   = 0.15   # max relative box-height difference allowed
COLOR_SIM_THRESH   = 0.5    # min HSV histogram correlation (0-1) to accept a match.
                             # Lower = more permissive (may merge different pigs of
                             # similar color); higher = stricter (may miss real matches).

# --- Counting zone defaults (percent of frame width/height) -----------------
# Replaces the old LINE_POSITION. A pig is counted the FIRST time its center
# point enters this rectangle. Adjustable live via the Controls window.
ROI_X_PCT_DEFAULT = 38      # left edge
ROI_Y_PCT_DEFAULT = 24      # top edge
ROI_W_PCT_DEFAULT = 44      # width
ROI_H_PCT_DEFAULT = 49      # height

# --- Image enhancement defaults ---------------------------------------------
BRIGHTNESS_DEFAULT = 0      # -100..100, added to pixel values
CONTRAST_DEFAULT   = 100    # percent, 100 = no change (10..300)
SHARPNESS_DEFAULT  = 0      # 0..5 strength, 0 = off
HUE_DEFAULT        = 0      # -180..180 degrees shift on the OpenCV Hue channel


def draw_ui(frame, pig_count, fps, active_ids):
    """Draw the count panel. Kept minimal on purpose."""
    cv2.rectangle(frame, (10, 10), (190, 110), (20, 20, 20), -1)
    cv2.rectangle(frame, (10, 10), (190, 110), (0, 255, 100), 2)
    cv2.putText(frame, "PIGS COUNTED", (20, 40),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 100), 1)
    cv2.putText(frame, str(pig_count), (20, 95),
                cv2.FONT_HERSHEY_DUPLEX, 2.0, (255, 255, 255), 3)

    frame_w = frame.shape[1]
    cv2.putText(frame, f"Tracking: {active_ids}", (frame_w - 200, 65),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1)
    return frame


def color_signature(frame, x1, y1, x2, y2):
    """Cheap appearance cue: a small HSV color histogram of the box crop.
    No neural net - just pixel math, effectively free per box."""
    h_img, w_img = frame.shape[:2]
    x1c, y1c = max(0, x1), max(0, y1)
    x2c, y2c = min(w_img, x2), min(h_img, y2)
    if x2c <= x1c or y2c <= y1c:
        return None
    crop = frame[y1c:y2c, x1c:x2c]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
    return hist


def hist_similarity(sig_a, sig_b):
    """1.0 = identical color distribution, lower = more different. 0 if either is missing."""
    if sig_a is None or sig_b is None:
        return 0.0
    return cv2.compareHist(sig_a, sig_b, cv2.HISTCMP_CORREL)


def find_lost_match(cx, cy, h, sig, lost_tracks, lost_appearance):
    """Re-attach a brand-new raw track_id to a recently-lost canonical id.
    Gated by position + size (cheap, coarse filter), then disambiguated by
    color-histogram similarity (cheap, finer filter) when more than one
    lost track is nearby - this is what lets us tell apart two pigs that
    happen to be close together instead of just giving up like a pure
    position-only match would have to."""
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
    candidates.sort(reverse=True)  # highest color similarity first
    return candidates[0][1]


def enhance_frame(frame, brightness, contrast_pct, sharpness, hue_shift):
    """Apply brightness/contrast, hue shift, and an unsharp-mask sharpen.
    Runs BEFORE detection, so poor camera lighting/color can be corrected
    and the detector sees the improved image too."""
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
    """Convert zone percentages to a clamped pixel rectangle (rx, ry, rw, rh)."""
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
    """Add trackbars directly onto the video window (no separate window)."""
    noop = lambda x: None
    # Short names on purpose - long names get cut off by OpenCV's own UI.
    # Full range/meaning of each is documented in the constants above.
    cv2.createTrackbar("Brightness", CONTROLS_WINDOW, BRIGHTNESS_DEFAULT + 100, 200, noop)
    cv2.createTrackbar("Contrast", CONTROLS_WINDOW, CONTRAST_DEFAULT, 300, noop)
    cv2.createTrackbar("Sharpness", CONTROLS_WINDOW, SHARPNESS_DEFAULT * 2, 10, noop)
    cv2.createTrackbar("Hue", CONTROLS_WINDOW, HUE_DEFAULT + 180, 360, noop)
    cv2.createTrackbar("Zone X", CONTROLS_WINDOW, ROI_X_PCT_DEFAULT, 100, noop)
    cv2.createTrackbar("Zone Y", CONTROLS_WINDOW, ROI_Y_PCT_DEFAULT, 100, noop)
    cv2.createTrackbar("Zone W", CONTROLS_WINDOW, ROI_W_PCT_DEFAULT, 100, noop)
    cv2.createTrackbar("Zone H", CONTROLS_WINDOW, ROI_H_PCT_DEFAULT, 100, noop)
    return True


def read_controls(show_window):
    """Read current trackbar values, or fall back to defaults if there's no GUI."""
    if not show_window:
        return {
            "brightness": BRIGHTNESS_DEFAULT,
            "contrast": CONTRAST_DEFAULT,
            "sharpness": SHARPNESS_DEFAULT,
            "hue": HUE_DEFAULT,
            "roi_x": ROI_X_PCT_DEFAULT,
            "roi_y": ROI_Y_PCT_DEFAULT,
            "roi_w": ROI_W_PCT_DEFAULT,
            "roi_h": ROI_H_PCT_DEFAULT,
        }
    return {
        "brightness": cv2.getTrackbarPos("Brightness", CONTROLS_WINDOW) - 100,
        "contrast": cv2.getTrackbarPos("Contrast", CONTROLS_WINDOW),
        "sharpness": cv2.getTrackbarPos("Sharpness", CONTROLS_WINDOW) / 2.0,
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
    print(f"  PORKCHOP — Pig Counter")
    print(f"  Model : {model_path}")
    print(f"  Video : {video_path}")
    print(f"  Tracker: {tracker}  |  imgsz: {imgsz}")
    print(f"  Device: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")

    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        sys.exit(1)

    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        sys.exit(1)

    if os.path.dirname(tracker) and not os.path.exists(tracker):
        print(f"Tracker config not found: {tracker}")
        sys.exit(1)

    model = YOLO(model_path)
    device = 0 if torch.cuda.is_available() else "cpu"

    cap = cv2.VideoCapture(video_path)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"  Resolution : {frame_w}x{frame_h}")
    print(f"  Source FPS : {fps_src:.1f}")
    print(f"  Total frames: {total_frames}\n")

    writer = None
    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps_src, (frame_w, frame_h))
        print(f"Saving output to: {OUTPUT_PATH}\n")

    if SHOW_WINDOW:
        try:
            cv2.namedWindow(VIDEO_WINDOW, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(VIDEO_WINDOW, max(480, frame_w), frame_h + 260)
            create_controls()
        except cv2.error as e:
            print("GUI init failed (likely a headless/no-GUI OpenCV build); running without preview/controls.")
            print(f"  -> {e}")
            SHOW_WINDOW = False

    # ── Tracking / counting state ──────────────────────────────────────────
    counted_ids   = set()
    pig_count     = 0
    zone_state    = {}    # canonical track_id -> was it inside the zone last frame?
    track_frame_count = defaultdict(int)

    canonical_of = {}
    last_pos     = {}
    last_appearance = {}   # canonical track_id -> color_signature(...)
    lost_tracks  = {}
    lost_appearance = {}   # canonical track_id -> color_signature(...), pending re-attach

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

                    # ── Zone-based counting (replaces line crossing) ──────
                    inside_now = in_zone(cx, cy, rx, ry, rw, rh)
                    if cid not in zone_state:
                        # First time this canonical id has been evaluated.
                        # If it's already inside the zone on its very first
                        # sighting, it's almost certainly an ID switch of a
                        # pig that was already counted, not a fresh entry -
                        # mark it counted (without incrementing) so it can't
                        # trigger a count later either.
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

        # Draw boxes - either fresh (this frame ran inference) or the last
        # known ones (this frame was skipped for speed)
        for (x1, y1, x2, y2, cid, conf) in drawn_boxes:
            color = (0, 200, 255) if cid in counted_ids else (255, 180, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"pig #{cid}  {conf:.2f}"
            (lw, lh_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
            cv2.rectangle(frame, (x1, y1 - lh_txt - 8), (x1 + lw + 4, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 0), 1)
            cv2.circle(frame, ((x1 + x2) // 2, (y1 + y2) // 2), 4, color, -1)

        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        # Draw the counting zone rectangle (replaces the old line)
        cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 255, 100), 3)
        cv2.putText(frame, "COUNT ZONE", (rx + 10, max(20, ry - 10)),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 100), 1)

        frame = draw_ui(frame, pig_count, fps, active_ids)

        if frame_idx % 30 == 0:
            pct = frame_idx / total_frames * 100 if total_frames > 0 else 0
            avg_fps = 30 / (now - window_start_time + 1e-9)
            window_start_time = now
            print(f"  Frame {frame_idx}/{total_frames} ({pct:.1f}%)  |  Pigs counted: {pig_count}  |  Avg FPS (last 30): {avg_fps:.1f}")

        if writer:
            writer.write(frame)

        if SHOW_WINDOW:
            try:
                cv2.imshow(VIDEO_WINDOW, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error as e:
                print("cv2.imshow failed; continuing without preview window.")
                print(f"  -> {e}")
                SHOW_WINDOW = False

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"FINAL COUNT: {pig_count} pigs")
    print(f"Frames processed: {frame_idx}")
    if SAVE_OUTPUT:
        print(f"Output saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PORKCHOP — Pig Counter")
    parser.add_argument("--model", type=str, default=MODEL_PATH, help="Path to trained best.pt")
    parser.add_argument("--video", type=str, default=VIDEO_PATH, help="Path to test video")
    parser.add_argument("--tracker", type=str, default=None,
                        help="Override tracker config path, e.g. bytetrack.yaml, for quick A/B tests")
    parser.add_argument("--no-reid", action="store_true",
                        help="Shortcut for --tracker bytetrack.yaml (isolates ReID cost)")
    parser.add_argument("--imgsz", type=int, default=None, help="Override IMG_SIZE for quick A/B tests")
    args = parser.parse_args()

    tracker_override = "botsort.yaml" if args.no_reid else args.tracker
    run(args.model, args.video, tracker_override=tracker_override, imgsz_override=args.imgsz)