"""
Batch pre-label ภาพหมูด้วย YOLO → ส่ง Annotation / Prediction เข้า Label Studio
รองรับ submit หลาย task พร้อมกัน (batch mode)

Usage:
    python label.py                              # direct mode, batch=10
    python label.py --mode direct --batch-size 20
    python label.py --mode predict-then-accept
    python label.py --dry-run                    # แสดงผลอย่างเดียว ไม่ส่งจริง
"""

import argparse
import json
import os
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from ultralytics import YOLO

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # fallback to print-based progress


# ===== ตั้งค่าตรงนี้ =====
CONFIG = {
    "ls_url":    "https://labelstudio.looksocial.work",
    "ls_token":  "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ0b2tlbl90eXBlIjoicmVmcmVzaCIsImV4cCI6ODA4OTMwMzU5MywiaWF0IjoxNzgyMTAzNTkzLCJqdGkiOiIzOTY2MDJhYzk0ODg0NDRjOTU4NTcwZDRhMzEyZjZmMCIsInVzZXJfaWQiOiIxIn0.lSZqfe-WbdetUmTkQTDmygkEKzzkUdv0ttxnGKeshks",
    "project_id": 26,

    # Model weights
    "model_path": r"D:\CountPIG\porkchop\runs\detect\models\pig_detector_yolo26m\weights\best.pt",

    # label ต้องตรงกับใน Labeling Interface
    "label_mapping": {
        0: "Pig",
    },
    "from_name": "label",
    "to_name":   "image",

    "confidence": 0.25,
}
# ========================

HEADERS = {
    "Authorization": f"Token {CONFIG['ls_token']}",
    "Content-Type": "application/json",
}


# ─────────────────────────────────────────────────────────────
# Label Studio API helpers
# ─────────────────────────────────────────────────────────────

def get_all_tasks() -> List[Dict[str, Any]]:
    """ดึง task ทั้งหมดจาก project"""
    tasks: List[Dict[str, Any]] = []
    page = 1
    print("📋 กำลังดึง task list จาก Label Studio...")
    while True:
        resp = requests.get(
            f"{CONFIG['ls_url']}/api/tasks",
            headers=HEADERS,
            params={"project": CONFIG["project_id"], "page": page, "page_size": 100},
        )
        resp.raise_for_status()
        data = resp.json()

        if isinstance(data, list):
            tasks.extend(data)
            break
        else:
            tasks.extend(data.get("tasks", []))
            if not data.get("next"):
                break
            page += 1

    print(f"   ✅ พบ {len(tasks)} tasks")
    return tasks


def delete_existing_predictions(task_id: int) -> None:
    """ลบ prediction เก่าของ task นี้ก่อน (ถ้ามี)"""
    resp = requests.get(
        f"{CONFIG['ls_url']}/api/predictions",
        headers=HEADERS,
        params={"task": task_id},
    )
    if resp.status_code == 200:
        results = resp.json()
        if isinstance(results, dict):
            results = results.get("results", [])
        for pred in results:
            requests.delete(
                f"{CONFIG['ls_url']}/api/predictions/{pred['id']}",
                headers=HEADERS,
            )


def download_image_to_temp(image_url: str) -> str:
    """ดาวน์โหลดภาพจาก Label Studio มาเก็บ temp"""
    full_url = CONFIG["ls_url"] + image_url if image_url.startswith("/") else image_url
    resp = requests.get(full_url, headers=HEADERS, stream=True)
    resp.raise_for_status()

    ext = Path(image_url.split("?", 1)[0]).suffix or ".jpg"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    for chunk in resp.iter_content(8192):
        tmp.write(chunk)
    tmp.close()
    return tmp.name


# ─────────────────────────────────────────────────────────────
# YOLO → Label Studio format conversion
# ─────────────────────────────────────────────────────────────

def build_ls_result(yolo_result: Any) -> Tuple[List[Dict[str, Any]], float]:
    """แปลง YOLO result → Label Studio result format + average score"""
    img_h, img_w = yolo_result.orig_shape
    results: List[Dict[str, Any]] = []

    for box in yolo_result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        label_name = CONFIG["label_mapping"].get(class_id, f"class_{class_id}")

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        results.append({
            "id": str(uuid.uuid4())[:8],
            "type": "rectanglelabels",
            "from_name": CONFIG["from_name"],
            "to_name": CONFIG["to_name"],
            "original_width": img_w,
            "original_height": img_h,
            "image_rotation": 0,
            "value": {
                "rotation": 0,
                "x": round((x1 / img_w) * 100, 4),
                "y": round((y1 / img_h) * 100, 4),
                "width": round(((x2 - x1) / img_w) * 100, 4),
                "height": round(((y2 - y1) / img_h) * 100, 4),
                "rectanglelabels": [label_name],
            },
            "score": round(confidence, 4),
        })

    # average score
    if results:
        avg_score = round(sum(r["score"] for r in results) / len(results), 4)
    else:
        avg_score = 0.0

    return results, avg_score


# ─────────────────────────────────────────────────────────────
# Submit methods
# ─────────────────────────────────────────────────────────────

def send_prediction(task_id: int, result: list, score: float, model_name: str) -> Dict:
    """ส่ง prediction เข้า Label Studio (ยังไม่ accepted — ต้อง accept ทีหลัง)"""
    payload = {
        "task": task_id,
        "result": result,
        "score": round(score, 4),
        "model_version": model_name,
    }
    resp = requests.post(
        f"{CONFIG['ls_url']}/api/predictions",
        headers=HEADERS,
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()


def send_annotation(task_id: int, result: list, model_name: str) -> Dict:
    """สร้าง annotation ตรงๆ → task ถือว่า completed ทันที"""
    # ลบ score field ออกจาก result เพราะ annotation ไม่ต้องใช้
    clean_result = []
    for r in result:
        entry = {k: v for k, v in r.items() if k != "score"}
        clean_result.append(entry)

    payload = {
        "result": clean_result,
        "was_cancelled": False,
        "ground_truth": False,
    }
    resp = requests.post(
        f"{CONFIG['ls_url']}/api/tasks/{task_id}/annotations/",
        headers=HEADERS,
        json=payload,
    )
    resp.raise_for_status()
    return resp.json()


def bulk_accept_predictions(task_ids: List[int]) -> Dict:
    """Bulk convert predictions → annotations สำหรับ task_ids ที่กำหนด"""
    payload = {
        "selectedItems": {
            "all": False,
            "included": task_ids,
        }
    }
    resp = requests.post(
        f"{CONFIG['ls_url']}/api/dm/actions",
        headers=HEADERS,
        json=payload,
        params={
            "id": "predictions_to_annotations",
            "project": CONFIG["project_id"],
        },
    )
    resp.raise_for_status()
    return resp.json() if resp.text else {}


# ─────────────────────────────────────────────────────────────
# Single-task processing
# ─────────────────────────────────────────────────────────────

def process_single_task(
    task: Dict[str, Any],
    model: Any,
    model_name: str,
    mode: str,
    dry_run: bool,
) -> Dict[str, Any]:
    """Predict + submit สำหรับ task เดียว — ใช้ใน ThreadPoolExecutor"""
    task_id = task["id"]
    image_url = task["data"].get("image", "")
    result_info: Dict[str, Any] = {
        "task_id": task_id,
        "status": "unknown",
        "n_boxes": 0,
        "avg_score": 0.0,
        "error": None,
    }

    if not image_url:
        result_info["status"] = "skipped"
        result_info["error"] = "ไม่พบ image URL"
        return result_info

    tmp_path: Optional[str] = None
    try:
        # 1. Download image
        tmp_path = download_image_to_temp(image_url)

        # 2. YOLO predict
        yolo_results = model.predict(tmp_path, conf=CONFIG["confidence"], verbose=False)
        if not yolo_results:
            result_info["status"] = "no_result"
            return result_info

        yolo_result = yolo_results[0]
        ls_result, avg_score = build_ls_result(yolo_result)
        n_boxes = len(ls_result)

        result_info["n_boxes"] = n_boxes
        result_info["avg_score"] = avg_score

        if n_boxes == 0:
            result_info["status"] = "no_detection"
            return result_info

        if dry_run:
            result_info["status"] = "dry_run"
            return result_info

        # 3. Submit
        if mode == "direct":
            send_annotation(task_id, ls_result, model_name)
            result_info["status"] = "annotated"
        else:  # predict-then-accept
            delete_existing_predictions(task_id)
            send_prediction(task_id, ls_result, avg_score, model_name)
            result_info["status"] = "predicted"

    except Exception as e:
        result_info["status"] = "error"
        result_info["error"] = str(e)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return result_info


# ─────────────────────────────────────────────────────────────
# Main runner
# ─────────────────────────────────────────────────────────────

def make_progress_bar(total: int, desc: str):
    """สร้าง progress bar — ใช้ tqdm ถ้ามี, ไม่งั้น fallback"""
    if tqdm is not None:
        return tqdm(total=total, desc=desc, unit="task", ncols=90)
    # Fallback: simple counter
    class FallbackBar:
        def __init__(self, total, desc):
            self.total = total
            self.desc = desc
            self.n = 0
        def update(self, n=1):
            self.n += n
            print(f"\r  {self.desc}: {self.n}/{self.total}", end="", flush=True)
        def close(self):
            print()
        def __enter__(self):
            return self
        def __exit__(self, *args):
            self.close()
    return FallbackBar(total, desc)


def run(args: argparse.Namespace) -> None:
    t0 = time.time()

    # 1. Load model
    model = YOLO(CONFIG["model_path"])
    model_name = Path(CONFIG["model_path"]).stem
    print(f"✅ โหลด model: {model_name}")

    # 2. Fetch tasks
    tasks = get_all_tasks()

    # 3. Filter
    if args.skip_annotated:
        original_count = len(tasks)
        tasks = [t for t in tasks if t.get("total_annotations", 0) == 0]
        skipped = original_count - len(tasks)
        if skipped > 0:
            print(f"   ⏭️  ข้าม {skipped} tasks ที่มี annotation แล้ว")

    if not tasks:
        print("❌ ไม่มี task ที่ต้องประมวลผล")
        return

    print(f"\n🔧 Mode: {args.mode} | Batch size: {args.batch_size} | Dry run: {args.dry_run}")
    print(f"🔍 กำลัง predict + submit {len(tasks)} tasks...\n")

    # 4. Process tasks with thread pool
    results: List[Dict[str, Any]] = []
    bar = make_progress_bar(len(tasks), "Processing")

    with bar:
        with ThreadPoolExecutor(max_workers=args.batch_size) as executor:
            futures = {
                executor.submit(
                    process_single_task, task, model, model_name, args.mode, args.dry_run
                ): task
                for task in tasks
            }

            for future in as_completed(futures):
                result = future.result()
                results.append(result)
                bar.update(1)

    # 5. Bulk accept predictions (predict-then-accept mode)
    if args.mode == "predict-then-accept" and not args.dry_run:
        predicted_ids = [r["task_id"] for r in results if r["status"] == "predicted"]
        if predicted_ids:
            print(f"\n🔄 Bulk accepting {len(predicted_ids)} predictions → annotations...")
            try:
                bulk_accept_predictions(predicted_ids)
                print("   ✅ Bulk accept สำเร็จ!")
                # Update status
                for r in results:
                    if r["status"] == "predicted":
                        r["status"] = "annotated"
            except Exception as e:
                print(f"   ❌ Bulk accept ล้มเหลว: {e}")
                print("   💡 ลอง accept ทีละ batch...")
                # Retry in smaller batches
                batch_size = 50
                for i in range(0, len(predicted_ids), batch_size):
                    batch = predicted_ids[i:i + batch_size]
                    try:
                        bulk_accept_predictions(batch)
                        print(f"      ✅ Batch {i // batch_size + 1} ({len(batch)} tasks) สำเร็จ")
                        for r in results:
                            if r["task_id"] in batch and r["status"] == "predicted":
                                r["status"] = "annotated"
                    except Exception as e2:
                        print(f"      ❌ Batch {i // batch_size + 1} ล้มเหลว: {e2}")

    # 6. Summary
    elapsed = time.time() - t0
    _print_summary(results, elapsed, args)


def _print_summary(results: List[Dict], elapsed: float, args: argparse.Namespace) -> None:
    """แสดงสรุปผลลัพธ์"""
    total = len(results)
    annotated = sum(1 for r in results if r["status"] == "annotated")
    predicted = sum(1 for r in results if r["status"] == "predicted")
    no_detection = sum(1 for r in results if r["status"] == "no_detection")
    errors = sum(1 for r in results if r["status"] == "error")
    dry_run_count = sum(1 for r in results if r["status"] == "dry_run")
    total_boxes = sum(r["n_boxes"] for r in results)

    print(f"\n{'=' * 55}")
    print(f"📊 สรุปผลลัพธ์")
    print(f"{'=' * 55}")
    print(f"   ⏱️  เวลาทั้งหมด     : {elapsed:.1f} วินาที")
    print(f"   📋 Tasks ทั้งหมด    : {total}")
    if args.dry_run:
        print(f"   🧪 Dry run          : {dry_run_count}")
    else:
        print(f"   ✅ Annotated        : {annotated}")
        if predicted > 0:
            print(f"   📌 Predicted (รอ accept) : {predicted}")
    print(f"   🚫 ไม่พบหมู         : {no_detection}")
    print(f"   ❌ Errors           : {errors}")
    print(f"   📦 กรอบทั้งหมด      : {total_boxes}")
    print(f"{'=' * 55}")

    if errors > 0:
        print("\n❌ Tasks ที่ error:")
        for r in results:
            if r["status"] == "error":
                print(f"   task_id={r['task_id']}: {r['error']}")

    if not args.dry_run and annotated > 0:
        print(f"\n🎉 เสร็จแล้ว! เข้า Label Studio ดูได้เลย")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch YOLO predict + submit annotations to Label Studio",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python label.py                                   # direct mode, batch=10
  python label.py --mode direct --batch-size 20     # concurrent 20 threads
  python label.py --mode predict-then-accept        # ส่ง prediction แล้ว bulk accept
  python label.py --dry-run                         # ทดสอบ ไม่ส่งจริง
  python label.py --no-skip-annotated               # ประมวลผลทุก task รวมที่ annotated แล้ว
        """,
    )
    parser.add_argument(
        "--mode",
        choices=["direct", "predict-then-accept"],
        default="direct",
        help="direct = สร้าง annotation ตรงๆ (task completed ทันที), "
             "predict-then-accept = ส่ง prediction แล้ว bulk accept (default: direct)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="จำนวน tasks ที่ประมวลผลพร้อมกัน (default: 10)",
    )
    parser.add_argument(
        "--skip-annotated",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="ข้าม task ที่มี annotation แล้ว (default: --skip-annotated)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="ทดสอบ predict อย่างเดียว ไม่ส่ง annotation/prediction จริง",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args)