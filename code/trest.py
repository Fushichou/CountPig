import cv2
import torch
from ultralytics import YOLO
from collections import defaultdict
import argparse
import os
import sys

MODEL_PATH = "D:\\CountPIG\\porkchop\\runs\\detect\\models\\pig_detector\\weights\\best.pt"
#MODEL_PATH = "D:\\CountPIG\\porkchop\\code\\runs\\detect\\trainNew\\weights\\best.pt"
VIDEO_PATH = "D:\\CountPIG\\porkchop\\infram.mp4"
LINE_POSITION = 0.45       
CONF_THRESHOLD = 0.50
IOU_THRESHOLD = 0.60
MIN_STABLE_FRAMES = 3
TRACKER = "bytetrack.yaml" 
SAVE_OUTPUT = True    
OUTPUT_PATH = "output_pig_count.mp4"

def draw_ui(frame, pig_count, fps, line_y, frame_w, active_ids):
    """Draw counting line, pig count, and FPS on frame."""
    # --- Counting line ---
    cv2.line(frame, (0, line_y), (frame_w, line_y), (0, 255, 100), 3)

    # Line label
    cv2.putText(frame, "COUNT LINE", (frame_w // 2 - 70, line_y - 10),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 255, 100), 1)

    # --- Counter box top-left ---
    cv2.rectangle(frame, (10, 10), (190, 110), (20, 20, 20), -1)
    cv2.rectangle(frame, (10, 10), (190, 110), (0, 255, 100), 2)

    cv2.putText(frame, "PIGS COUNTED", (20, 40),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, (0, 255, 100), 1)
    cv2.putText(frame, str(pig_count), (20, 95),
                cv2.FONT_HERSHEY_DUPLEX, 2.0, (255, 255, 255), 3)

    # --- FPS & active tracks ---
    #cv2.putText(frame, f"FPS: {fps:.1f}", (frame_w - 150, 35),
    #            cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1)
    cv2.putText(frame, f"Tracking: {active_ids}", (frame_w - 200, 65),
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (200, 200, 200), 1)

    return frame

def run(model_path, video_path):
    # ── Load model ──────────────────────────────────────────────────────────
    print(f"  PORKCHOP — Pig Counter")
    print(f"  Model : {model_path}")
    print(f"  Video : {video_path}")
    print(f"  Device: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")

    if not os.path.exists(model_path):
        print(f"Model not found: {model_path}")
        sys.exit(1)

    if not os.path.exists(video_path):
        print(f"Video not found: {video_path}")
        sys.exit(1)

    model = YOLO(model_path)
    device = 0 if torch.cuda.is_available() else "cpu"

    # ── Open video ──────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(video_path)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_src = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    line_y = int(frame_h * LINE_POSITION)

    print(f"  Resolution : {frame_w}x{frame_h}")
    print(f"  Source FPS : {fps_src:.1f}")
    print(f"  Total frames: {total_frames}")
    print(f"  Counting line at y={line_y} (center of frame)\n")

    # ── Video writer ─────────────────────────────────────────────────────────
    writer = None
    if SAVE_OUTPUT:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(OUTPUT_PATH, fourcc, fps_src, (frame_w, frame_h))
        print(f"Saving output to: {OUTPUT_PATH}\n")

    # ── Tracking state ────────────────────────────────────────────────────────
    counted_ids   = set()    # track IDs already counted
    pig_count     = 0
    # Store last known y position per track to detect crossing direction
    last_y        = {}       # track_id → last center_y
    track_frame_count = defaultdict(int)

    import time
    prev_time = time.time()
    frame_idx = 0

    # ── Main loop ─────────────────────────────────────────────────────────────
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        # Run tracker
        results = model.track(
            frame,
            persist=True,
            tracker=TRACKER,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            device=device,
            verbose=False,
        )

        active_ids = 0

        if results[0].boxes.id is not None:
            boxes      = results[0].boxes.xyxy.cpu().numpy()
            track_ids  = results[0].boxes.id.int().cpu().tolist()
            confs      = results[0].boxes.conf.cpu().numpy()
            active_ids = len(track_ids)

            for box, track_id, conf in zip(boxes, track_ids, confs):
                x1, y1, x2, y2 = map(int, box)
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                track_frame_count[track_id] += 1
                is_stable = track_frame_count[track_id] >= MIN_STABLE_FRAMES
 
                if not is_stable:
                    continue

                if track_id in last_y:
                    prev_cy = last_y[track_id]
                    crossed = (
                        (prev_cy < line_y <= cy) or
                        (prev_cy > line_y >= cy)
                    )
                    if crossed and track_id not in counted_ids:
                        counted_ids.add(track_id)
                        pig_count += 1
                        print(f"Pig #{pig_count} counted! (track_id={track_id}, frame={frame_idx})")

                last_y[track_id] = cy

                # วาดกรอบ
                color = (0, 200, 255) if track_id in counted_ids else (255, 180, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"pig #{track_id}  {conf:.2f}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, y1 - lh - 8), (x1 + lw + 4, y1), color, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_DUPLEX, 0.5, (0, 0, 0), 1)
                cv2.circle(frame, (cx, cy), 4, color, -1)

        # ── FPS ─────────────────────────────────────────────────────────────
        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        # ── Draw UI ──────────────────────────────────────────────────────────
        frame = draw_ui(frame, pig_count, fps, line_y, frame_w, active_ids)

        # Progress
        if frame_idx % 30 == 0:
            pct = frame_idx / total_frames * 100 if total_frames > 0 else 0
            print(f"  Frame {frame_idx}/{total_frames} ({pct:.1f}%)  |  Pigs counted: {pig_count}")

        if writer:
            writer.write(frame)

        cv2.imshow("Pig Counter (press Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    # ── Cleanup ───────────────────────────────────────────────────────────────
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
    parser.add_argument("--model", type=str, default=MODEL_PATH,
                        help="Path to trained best.pt")
    parser.add_argument("--video", type=str, default=VIDEO_PATH,
                        help="Path to test video")
    parser.add_argument("--line",  type=float, default=LINE_POSITION,
                        help="Line position 0.0-1.0 (default 0.5 = middle)")
    args = parser.parse_args()

    LINE_POSITION = args.line
    run(args.model, args.video)