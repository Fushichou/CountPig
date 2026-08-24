#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ls_obb_predictor.py
===================
YOLO OBB Auto Prediction for Label Studio
- Fetches all tasks from a Label Studio project
- Skips tasks that already have human annotations
- Runs YOLO OBB inference on remaining tasks
- Uploads predictions back to Label Studio
"""

import os
import sys
import gc
import math
import urllib.parse
import requests
import torch
from pathlib import Path
from PIL import Image

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        total = len(iterable) if hasattr(iterable, '__len__') else "?"
        print(f"[INFO] Starting ({total} items)...")
        for i, item in enumerate(iterable):
            yield item
            if i % 10 == 0 and i > 0:
                print(f"  Processed {i}/{total}...")

try:
    from ultralytics import YOLO
except ImportError:
    print("[ERROR] ultralytics not installed. Run: pip install ultralytics")
    sys.exit(1)

# ============================================================
#  USER CONFIGURATION  (แก้ไขตรงนี้ก่อนใช้งาน)
# ============================================================

LABEL_STUDIO_URL   = "https://labelstudio.looksocial.work"
LABEL_STUDIO_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0b2tlbl90eXBlIjoicmVmcmVzaCIsImV4cCI6ODA5MTI5Mzk5OSwiaWF0IjoxNzg0MDkzOTk5LCJqdGkiOiI4M2Q4Zjk2MDIxMGY0NDI1OTZlMTUwMjAxZTE3MWE1MiIsInVzZXJfaWQiOiIxIn0.1gmWrO6HNHLMlIkuYZL4ml0cfZUg4jDlty2Jl_5jJ7M"
PROJECT_ID         = 53
YOLO_MODEL_PATH    = "D:\CountPIG\porkchop\code\YOLO26N100EpochOBB.pt"  # โมเดลอยู่ในโฟลเดอร์เดียวกัน

CONFIDENCE_THRESHOLD = 0.50   # ค่า confidence ต่ำสุด (0.0 - 1.0)
CLASS_NAMES = ["Pig"]         # ชื่อ class ตามลำดับ index ของโมเดล
MODEL_VERSION_TAG = "YOLO_Predict"  # ชื่อ version ที่จะแสดงใน Label Studio

# ============================================================

def get_auth_headers(token: str, ls_url: str) -> dict:
    """Build Authorization headers, auto-refreshes JWT tokens."""
    token = token.strip()
    if token.startswith("eyJ"):
        try:
            resp = requests.post(
                f"{ls_url.rstrip('/')}/api/token/refresh",
                json={"refresh": token}, timeout=15
            )
            if resp.status_code == 200:
                access = resp.json().get("access")
                return {"Authorization": f"Bearer {access}", "Content-Type": "application/json"}
        except Exception:
            pass
    return {"Authorization": f"Token {token}", "Content-Type": "application/json"}


def get_all_tasks(headers: dict, ls_url: str, project_id: int) -> list:
    """Fetch all tasks from Label Studio with pagination."""
    tasks, page, page_size = [], 1, 100
    base = ls_url.rstrip('/')
    print(f"Fetching tasks for Project {project_id}...")
    while True:
        url = f"{base}/api/tasks/?project={project_id}&page={page}&page_size={page_size}"
        try:
            resp = requests.get(url, headers=headers, timeout=30)
        except requests.RequestException as e:
            print(f"[ERROR] Network error on page {page}: {e}")
            break
        if resp.status_code != 200:
            print(f"[ERROR] HTTP {resp.status_code} fetching page {page}")
            break
        data = resp.json()
        if isinstance(data, list):
            tasks.extend(data)
            break
        page_tasks = data.get("tasks", [])
        if not page_tasks:
            break
        tasks.extend(page_tasks)
        if len(page_tasks) < page_size:
            break
        page += 1
    return tasks


def get_image_url(task: dict) -> str | None:
    """Extract image URL from task data."""
    data = task.get("data", {})
    for val in data.values():
        if isinstance(val, str) and any(
            val.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.webp', '.bmp']
        ):
            return val
    return None


def resolve_image(image_url: str, headers: dict, cache_dir: Path) -> str:
    """Resolve image URL to a local file path, downloading if necessary."""
    # Handle /data/local-files/?d=... style URLs
    if "/data/local-files/" in image_url:
        from urllib.parse import urlparse, parse_qs
        parsed = urlparse(image_url)
        qs = parse_qs(parsed.query)
        if 'd' in qs:
            local_path = qs['d'][0].strip("'\"")
            if os.path.exists(local_path):
                return local_path

    # Handle file:// protocol
    if image_url.startswith("file://"):
        path = image_url.replace("file://", "")
        if os.name == 'nt' and path.startswith("/"):
            path = path.lstrip("/")
        return path

    # Already a local path
    if os.path.exists(image_url):
        return image_url

    # Build full URL if relative
    ls_base = LABEL_STUDIO_URL.rstrip('/')
    full_url = image_url if image_url.startswith("http") else f"{ls_base}{image_url}"

    # Download to cache
    filename = os.path.basename(image_url.split("?")[0]) or f"img_{abs(hash(image_url))}.jpg"
    local_path = cache_dir / filename
    if local_path.exists():
        return str(local_path)

    resp = requests.get(full_url, headers=headers, timeout=60)
    if resp.status_code == 200:
        with open(local_path, "wb") as f:
            f.write(resp.content)
        return str(local_path)
    raise RuntimeError(f"Cannot download image (HTTP {resp.status_code}): {full_url}")


def clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return max(lo, min(val, hi))


def points_to_rotated_rect(x1, y1, x2, y2, x3, y3, x4, y4, img_w: int, img_h: int) -> dict:
    """Convert 4 normalized corner points (OBB) to Label Studio rotated rectangle format."""
    pts_px = [(x1*img_w, y1*img_h), (x2*img_w, y2*img_h),
              (x3*img_w, y3*img_h), (x4*img_w, y4*img_h)]

    cx = sum(p[0] for p in pts_px) / 4.0
    cy = sum(p[1] for p in pts_px) / 4.0

    base_angle = math.atan2(pts_px[1][1] - pts_px[0][1], pts_px[1][0] - pts_px[0][0])
    cos_v, sin_v = math.cos(-base_angle), math.sin(-base_angle)
    rotated = [
        (((p[0]-cx)*cos_v - (p[1]-cy)*sin_v + cx),
         ((p[0]-cx)*sin_v + (p[1]-cy)*cos_v + cy))
        for p in pts_px
    ]

    order = sorted(range(4), key=lambda i: rotated[i][1])
    top = order[:2]
    idx_tl = top[0] if rotated[top[0]][0] < rotated[top[1]][0] else top[1]
    idx_tr = top[1] if idx_tl == top[0] else top[0]
    idx_bl = order[2] if rotated[order[2]][0] < rotated[order[3]][0] else order[3]

    p_tl = pts_px[idx_tl]
    p_tr = pts_px[idx_tr]
    p_bl = pts_px[idx_bl]

    w_px = math.hypot(p_tr[0]-p_tl[0], p_tr[1]-p_tl[1])
    h_px = math.hypot(p_bl[0]-p_tl[0], p_bl[1]-p_tl[1])
    angle_deg = math.degrees(math.atan2(p_tr[1]-p_tl[1], p_tr[0]-p_tl[0])) % 360.0

    return {
        "x":        clamp((p_tl[0] / img_w) * 100.0),
        "y":        clamp((p_tl[1] / img_h) * 100.0),
        "width":    clamp((w_px    / img_w) * 100.0),
        "height":   clamp((h_px    / img_h) * 100.0),
        "rotation": angle_deg,
    }


def main():
    print("=" * 65)
    print("  LABEL STUDIO — YOLO OBB AUTO PREDICTOR")
    print("=" * 65)
    print(f"  Project ID  : {PROJECT_ID}")
    print(f"  LS URL      : {LABEL_STUDIO_URL}")
    print(f"  Model       : {YOLO_MODEL_PATH}")
    print(f"  Confidence  : {CONFIDENCE_THRESHOLD}")
    print("=" * 65)

    # Validate configuration
    if "YOUR_API_TOKEN" in LABEL_STUDIO_TOKEN or not LABEL_STUDIO_TOKEN.strip():
        print("[ERROR] Please set LABEL_STUDIO_TOKEN in the script first!")
        sys.exit(1)
    if not os.path.exists(YOLO_MODEL_PATH):
        print(f"[ERROR] Model not found: {YOLO_MODEL_PATH}")
        sys.exit(1)

    cache_dir = Path("image_cache")
    cache_dir.mkdir(exist_ok=True)

    # Load model
    print("\nLoading YOLO OBB model...")
    model = YOLO(YOLO_MODEL_PATH)
    print("[OK] Model loaded.\n")

    # Connect to Label Studio
    headers = get_auth_headers(LABEL_STUDIO_TOKEN, LABEL_STUDIO_URL)

    # Fetch and filter tasks
    all_tasks = get_all_tasks(headers, LABEL_STUDIO_URL, PROJECT_ID)
    print(f"Total tasks retrieved : {len(all_tasks)}")

    tasks_to_process, skipped = [], 0
    for task in all_tasks:
        if task.get("total_annotations", 0) > 0 or task.get("is_labeled", False):
            skipped += 1
        else:
            tasks_to_process.append(task)

    print(f"Skipped (annotated)   : {skipped}")
    print(f"Tasks to predict      : {len(tasks_to_process)}\n")

    if not tasks_to_process:
        print("Nothing to do. Exiting.")
        return

    success_count, fail_count = 0, 0
    ls_base = LABEL_STUDIO_URL.rstrip('/')

    for task in tqdm(tasks_to_process, desc="Predicting"):
        task_id = task.get("id")
        image_url = get_image_url(task)
        if not image_url:
            fail_count += 1
            continue

        try:
            local_path = resolve_image(image_url, headers, cache_dir)

            with Image.open(local_path) as img:
                img_w, img_h = img.size

            with torch.no_grad():
                result = model(local_path, verbose=False, conf=CONFIDENCE_THRESHOLD)[0]

            result_list = []
            if hasattr(result, 'obb') and result.obb is not None:
                for idx in range(len(result.obb.cls)):
                    cls_id = int(result.obb.cls[idx].item())
                    conf   = float(result.obb.conf[idx].item())
                    pts    = result.obb.xyxyxyxyn[idx].cpu().numpy().flatten().tolist()

                    if len(pts) != 8:
                        continue

                    class_name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else f"class_{cls_id}"
                    value = points_to_rotated_rect(*pts, img_w, img_h)
                    value["rectanglelabels"] = [class_name]

                    result_list.append({
                        "from_name": "label",
                        "to_name":   "image",
                        "type":      "rectanglelabels",
                        "value":     value,
                        "score":     conf,
                        "original_width":  img_w,
                        "original_height": img_h,
                    })

            avg_score = (sum(r["score"] for r in result_list) / len(result_list)) if result_list else 1.0

            payload = {
                "task":          task_id,
                "result":        result_list,
                "score":         avg_score,
                "model_version": MODEL_VERSION_TAG,
            }

            resp = requests.post(f"{ls_base}/api/predictions/", json=payload, headers=headers, timeout=20)
            if resp.status_code == 401:
                headers = get_auth_headers(LABEL_STUDIO_TOKEN, LABEL_STUDIO_URL)
                resp = requests.post(f"{ls_base}/api/predictions/", json=payload, headers=headers, timeout=20)

            if resp.status_code in (200, 201):
                success_count += 1
            else:
                print(f"\n[WARN] Task {task_id}: HTTP {resp.status_code} - {resp.text[:120]}")
                fail_count += 1

        except Exception as e:
            print(f"\n[ERROR] Task {task_id}: {e}")
            fail_count += 1
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    print("\n" + "=" * 55)
    print(" SUMMARY")
    print("=" * 55)
    print(f"  Uploaded successfully : {success_count}")
    print(f"  Failed               : {fail_count}")
    print(f"  Total processed      : {len(tasks_to_process)}")
    print("=" * 55)


if __name__ == "__main__":
    main()
