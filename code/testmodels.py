"""
evaluate_models.py — PORKCHOP Model Evaluation Tool
เปรียบเทียบ YOLO model หลายตัวบน test set เดียวกัน
ผลออกมาเป็น PNG charts + CSV report

Usage:
    python evaluate_models.py
    python evaluate_models.py --skip-eval   # ใช้ผลที่แคชไว้ใน results_raw.json (ถ้ามี)
"""

import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless — ไม่ต้องมี display
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict
from pathlib import Path
import argparse
import time
import json
import sys

try:
    from ultralytics import YOLO
except ImportError:
    sys.exit("กรุณาติดตั้ง ultralytics ก่อน:  pip install ultralytics")


# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG — แก้ไขส่วนนี้เท่านั้น
# ═══════════════════════════════════════════════════════════════════════════

MODELS = {
    "Model yolo11m": r"D:\CountPIG\porkchop\model\yolo11mpigdetect.pt",
    "Model yolo26m": r"D:\CountPIG\porkchop\model\yolo26mpig.pt",
    #"Model v3": r"D:\CountPIG\runs\detect\v3\weights\best.pt",
}

# ground_truth = จำนวนหมูที่นับด้วยมือ (ข้ามเส้นในทิศที่นับ)
VIDEOS = {
    "Normal":    {"path": r"D:\CountPIG\porkchop\pig1.mp4",   "ground_truth": 47},
    "Low Light": {"path": r"D:\CountPIG\porkchop\pigcctv2.mp4",     "ground_truth": 23},
    "Crowded":   {"path": r"D:\CountPIG\porkchop\infram - Trim.mp4",    "ground_truth": 61},
    "Fast":      {"path": r"D:\CountPIG\porkchop\pig2.mp4",     "ground_truth": 38},
}

# ค่า parameter ต้องเหมือนกัน 100% ทุก model
PARAMS = {
    "conf":              0.50,
    "iou":               0.60,
    "min_stable_frames": 3,
    "tracker":           "bytetrack.yaml",
    "line_position":     0.45,   # 0.0–1.0 ตำแหน่งเส้นนับ (y)
}

OUTPUT_DIR = Path("eval_results")

# ─── สีและธีม (dark theme เหมือน porkchop app) ──────────────────────────
MODEL_COLORS = ["#00e676", "#2979ff", "#ff6d00", "#e040fb",
                "#ffea00", "#00bcd4", "#f06292", "#aed581"]
BG         = "#1a1a1a"
CARD       = "#242424"
GRID_COL   = "#333333"
TXT        = "#e0e0e0"
MUT        = "#888888"

# ═══════════════════════════════════════════════════════════════════════════
#  COUNTING ENGINE — logic เหมือน porkchop_fixed.py ทุกอย่าง
# ═══════════════════════════════════════════════════════════════════════════

def count_pigs_on_video(model: "YOLO", video_path: str, params: dict) -> dict:
    """
    รันการนับหมูบนวิดีโอ 1 ไฟล์
    คืนค่า: dict ของ metrics ทั้งหมดพร้อม fps_trace สำหรับ chart
    """
    device = 0 if torch.cuda.is_available() else "cpu"

    cap          = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src      = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line_y       = int(frame_h * params["line_position"])

    # tracking state
    counted_ids       = set()
    last_y            = {}
    track_frame_count = defaultdict(int)
    pig_count         = 0

    # metric collectors
    fps_list    = []
    conf_list   = []
    det_list    = []
    frame_idx   = 0

    while cap.isOpened():
        t0 = time.perf_counter()

        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # ── print progress ─────────────────────────────────────────────
        if total_frames > 0 and frame_idx % max(1, total_frames // 20) == 0:
            pct = frame_idx / total_frames * 100
            bar = "=" * int(pct / 5) + "-" * (20 - int(pct / 5))
            print(f"\r    [{bar}] {pct:4.0f}%  count={pig_count}", end="", flush=True)

        # ── YOLO tracking ──────────────────────────────────────────────
        results = model.track(
            frame,
            persist=True,
            tracker=params["tracker"],
            conf=params["conf"],
            iou=params["iou"],
            device=device,
            verbose=False,
        )

        n_det = 0
        if results[0].boxes.id is not None:
            boxes     = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.int().cpu().tolist()
            confs_arr = results[0].boxes.conf.cpu().numpy()
            n_det     = len(track_ids)
            conf_list.extend(confs_arr.tolist())

            for box, track_id, conf in zip(boxes, track_ids, confs_arr):
                x1, y1, x2, y2 = map(int, box)
                cy = int((y1 + y2) / 2)

                track_frame_count[track_id] += 1

                # อัพเดตตำแหน่งทุกเฟรม (ก่อน stability check)
                prev_cy = last_y.get(track_id)
                last_y[track_id] = cy

                if track_frame_count[track_id] < params["min_stable_frames"]:
                    continue

                if prev_cy is not None:
                    # Bottom → Top : นับเพิ่ม
                    if prev_cy > line_y >= cy:
                        if track_id not in counted_ids:
                            counted_ids.add(track_id)
                            pig_count += 1
                    # Top → Bottom : หักลบ (ย้อนกลับ)
                    elif prev_cy < line_y <= cy:
                        if track_id in counted_ids:
                            counted_ids.discard(track_id)
                            pig_count = max(0, pig_count - 1)

        det_list.append(n_det)
        fps_list.append(1.0 / max(time.perf_counter() - t0, 1e-9))

    cap.release()
    print()  # newline หลัง progress bar

    fps_arr = np.array(fps_list, dtype=float)
    return {
        "predicted":      pig_count,
        "fps_mean":       float(np.mean(fps_arr)),
        "fps_p5":         float(np.percentile(fps_arr, 5)),
        "fps_max":        float(np.max(fps_arr)),
        "avg_conf":       float(np.mean(conf_list)) if conf_list else 0.0,
        "avg_detections": float(np.mean(det_list)),
        "total_frames":   frame_idx,
        "fps_trace":      fps_arr.tolist(),
    }


# ═══════════════════════════════════════════════════════════════════════════
#  EVALUATION RUNNER — model × video matrix
# ═══════════════════════════════════════════════════════════════════════════

def run_evaluation(models: dict, videos: dict, params: dict) -> list[dict]:
    """
    รันทุก combination ของ model × video
    คืนค่า list of result dicts (raw, ก่อน compute derived metrics)
    """
    rows  = []
    total = len(models) * len(videos)
    done  = 0

    for model_name, model_path in models.items():
        print(f"\n{'═'*60}")
        print(f"  Model : {model_name}")
        print(f"  Path  : {model_path}")

        if not Path(model_path).exists():
            print(f"  ⚠  ไม่พบไฟล์ model — ข้ามไป")
            continue

        model = YOLO(model_path)

        for video_name, vinfo in videos.items():
            done += 1
            vpath = vinfo["path"]
            gt    = vinfo["ground_truth"]
            print(f"\n  [{done}/{total}]  Video: {video_name}  (GT = {gt})")

            if not Path(vpath).exists():
                print(f"  ⚠  ไม่พบวิดีโอ — ข้ามไป")
                continue

            t_start = time.time()
            m = count_pigs_on_video(model, vpath, params)
            elapsed = time.time() - t_start

            err    = m["predicted"] - gt
            acc    = max(0.0, (1 - abs(err) / gt) * 100) if gt > 0 else 0.0
            direction = "overcount" if err > 0 else ("undercount" if err < 0 else "exact")

            print(f"    Predicted={m['predicted']:3d}  Error={err:+d}  "
                  f"({direction})  Acc={acc:.1f}%  "
                  f"FPS={m['fps_mean']:.1f}  "
                  f"time={elapsed:.0f}s")

            rows.append({
                "model":        model_name,
                "video":        video_name,
                "ground_truth": gt,
                "predicted":    m["predicted"],
                "error":        err,
                "abs_error":    abs(err),
                "count_acc":    round(acc, 2),
                "fps_mean":     round(m["fps_mean"], 2),
                "fps_p5":       round(m["fps_p5"],  2),
                "fps_max":      round(m["fps_max"],  2),
                "avg_conf":     round(m["avg_conf"] * 100, 2),
                "avg_det":      round(m["avg_detections"], 1),
                "total_frames": m["total_frames"],
                "fps_trace":    m["fps_trace"],  # ไม่ export ลง CSV
            })

    return rows


# ═══════════════════════════════════════════════════════════════════════════
#  CHART HELPERS
# ═══════════════════════════════════════════════════════════════════════════

def _ax_style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(CARD)
    ax.tick_params(colors=TXT, labelsize=9)
    ax.xaxis.label.set_color(TXT)
    ax.yaxis.label.set_color(TXT)
    ax.title.set_color(TXT)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_COL)
    ax.grid(axis="y", color=GRID_COL, linewidth=0.6, zorder=0)
    if title:   ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    if xlabel:  ax.set_xlabel(xlabel, fontsize=9)
    if ylabel:  ax.set_ylabel(ylabel, fontsize=9)


def _bar_labels(ax, bars, fmt="{:.1f}", suffix=""):
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2,
                h + ax.get_ylim()[1] * 0.012,
                fmt.format(h) + suffix,
                ha="center", va="bottom",
                fontsize=8, fontweight="bold", color=TXT)


# ═══════════════════════════════════════════════════════════════════════════
#  FIGURE 1 — Overview (3 rows × 2 cols)
# ═══════════════════════════════════════════════════════════════════════════

def fig_overview(df: pd.DataFrame, colors: dict, out_dir: Path):
    model_names = list(colors.keys())
    video_names = df["video"].unique().tolist()
    n_m = len(model_names)

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(18, 14))
    fig.patch.set_facecolor(BG)
    fig.suptitle("PORKCHOP — Model Evaluation Report",
                 fontsize=16, fontweight="bold", color=TXT, y=0.98)

    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.50, wspace=0.38,
                           left=0.06, right=0.97,
                           top=0.93, bottom=0.06)

    # ── ROW 0: Count Accuracy · FPS · Confidence ──────────────────────

    # 0A — Count Accuracy avg
    ax = fig.add_subplot(gs[0, 0])
    vals = df.groupby("model")["count_acc"].mean().reindex(model_names)
    bars = ax.bar(range(n_m), vals.values, width=0.55,
                  color=[colors[m] for m in model_names], zorder=3)
    ax.set_ylim(0, 115)
    ax.axhline(100, color="#555", linewidth=1, linestyle="--")
    ax.set_xticks(range(n_m))
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    _bar_labels(ax, bars, suffix="%")
    _ax_style(ax, "Count Accuracy (avg across videos)", ylabel="%")

    # 0B — FPS mean + worst-5%
    ax = fig.add_subplot(gs[0, 1])
    mean_fps = df.groupby("model")["fps_mean"].mean().reindex(model_names)
    p5_fps   = df.groupby("model")["fps_p5"].mean().reindex(model_names)
    x, w = np.arange(n_m), 0.35
    b1 = ax.bar(x - w/2, mean_fps.values, width=w, zorder=3,
                color=[colors[m] for m in model_names], label="Mean FPS")
    b2 = ax.bar(x + w/2, p5_fps.values,  width=w, zorder=3,
                color=[colors[m] for m in model_names], alpha=0.40,
                label="Worst 5% FPS")
    for bar, v in zip(b1, mean_fps.values):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.3, f"{v:.0f}",
                ha="center", va="bottom", fontsize=8, color=TXT, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.legend(fontsize=8, facecolor=CARD, edgecolor=GRID_COL, labelcolor=TXT)
    _ax_style(ax, "Speed (FPS)", ylabel="Frames / sec")

    # 0C — Avg detection confidence
    ax = fig.add_subplot(gs[0, 2])
    vals = df.groupby("model")["avg_conf"].mean().reindex(model_names)
    bars = ax.bar(range(n_m), vals.values, width=0.55,
                  color=[colors[m] for m in model_names], zorder=3)
    ax.set_ylim(0, 115)
    ax.set_xticks(range(n_m))
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    _bar_labels(ax, bars, suffix="%")
    _ax_style(ax, "Avg Detection Confidence", ylabel="%")

    # ── ROW 1: Heatmap + Radar ─────────────────────────────────────────

    # 1A–1B — Count Error heatmap (2 columns wide)
    ax = fig.add_subplot(gs[1, 0:2])
    pivot = (df.pivot(index="model", columns="video", values="error")
               .reindex(index=model_names))
    vmax = max(abs(pivot.values[~np.isnan(pivot.values)]).max(), 1)
    im = ax.imshow(pivot.values, cmap="RdYlGn",
                   vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_yticks(range(len(model_names)))
    ax.set_xticklabels(pivot.columns.tolist(), fontsize=10, color=TXT)
    ax.set_yticklabels(model_names, fontsize=10, color=TXT)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_edgecolor(GRID_COL)
    for i in range(len(model_names)):
        for j in range(len(pivot.columns)):
            v = pivot.values[i, j]
            if np.isnan(v):
                label = "N/A"
            else:
                label = f"{int(v):+d}"
            txt_color = "black" if abs(v) < vmax * 0.6 else "white"
            ax.text(j, i, label, ha="center", va="center",
                    fontsize=14, fontweight="bold", color=txt_color)
    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.ax.tick_params(colors=TXT, labelsize=8)
    cbar.set_label("Count Error  (+= overcount  −= undercount)",
                   color=TXT, fontsize=8)
    ax.set_title("Count Error per Video  (0 = perfect)",
                 fontsize=11, fontweight="bold", color=TXT, pad=10)

    # 1C — Radar
    ax_r = fig.add_subplot(gs[1, 2], polar=True)
    labels = ["Count\nAccuracy", "Speed\n(FPS)", "Confidence", "Consistency"]
    N      = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    summary = df.groupby("model").agg(
        acc   = ("count_acc", "mean"),
        fps   = ("fps_mean",  "mean"),
        conf  = ("avg_conf",  "mean"),
        cons  = ("count_acc", lambda x: max(0, 100 - x.std())),
    ).reindex(model_names)
    fps_max = summary["fps"].max() or 1
    summary["fps_n"] = (summary["fps"] / fps_max) * 100

    for m in model_names:
        row  = summary.loc[m]
        vals = [row["acc"], row["fps_n"], row["conf"], row["cons"]]
        vals = [max(0, min(100, v)) for v in vals] + [vals[0]]
        ax_r.plot(angles, vals, color=colors[m], linewidth=2.2, label=m)
        ax_r.fill(angles, vals, color=colors[m], alpha=0.12)

    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(labels, fontsize=9, color=TXT)
    ax_r.set_ylim(0, 100)
    ax_r.set_yticks([25, 50, 75, 100])
    ax_r.set_yticklabels(["25", "50", "75", "100"], fontsize=7, color=MUT)
    ax_r.tick_params(colors=TXT)
    ax_r.set_facecolor(CARD)
    ax_r.spines["polar"].set_color(GRID_COL)
    ax_r.yaxis.grid(True, color=GRID_COL, linewidth=0.5)
    ax_r.xaxis.grid(True, color=GRID_COL, linewidth=0.5)
    ax_r.set_title("Overall Comparison",
                   fontsize=11, fontweight="bold", color=TXT, pad=16)
    ax_r.legend(loc="upper right", bbox_to_anchor=(1.55, 1.18),
                fontsize=8, facecolor=CARD, edgecolor=GRID_COL, labelcolor=TXT)

    # ── ROW 2: Predicted vs GT per video ──────────────────────────────
    for vi, video_name in enumerate(video_names[:3]):   # สูงสุด 3 วิดีโอใน row นี้
        ax = fig.add_subplot(gs[2, vi])
        sub = (df[df["video"] == video_name]
               .set_index("model").reindex(model_names))
        gt = sub["ground_truth"].iloc[0]
        bars = ax.bar(range(n_m), sub["predicted"].values, width=0.6, zorder=3,
                      color=[colors[m] for m in model_names])
        ax.axhline(gt, color="#ff1744", linewidth=2.5, linestyle="--",
                   label=f"GT = {gt}", zorder=4)
        for bar, v in zip(bars, sub["predicted"].values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(0.3, gt * 0.01),
                    str(int(v)), ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color=TXT)
        ax.set_xticks(range(n_m))
        ax.set_xticklabels(model_names, rotation=18, ha="right", fontsize=8)
        ax.legend(fontsize=8, facecolor=CARD, edgecolor=GRID_COL, labelcolor=TXT)
        _ax_style(ax, f'Predicted vs GT\n"{video_name}"', ylabel="Count")

    path = out_dir / "report_overview.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


# ═══════════════════════════════════════════════════════════════════════════
#  FIGURE 2 — FPS Timeline (ทุก model บนวิดีโอแรก)
# ═══════════════════════════════════════════════════════════════════════════

def fig_fps_trace(df: pd.DataFrame, colors: dict, out_dir: Path):
    first_video = df["video"].iloc[0]
    sub = df[df["video"] == first_video].copy()

    fig, ax = plt.subplots(figsize=(14, 4))
    fig.patch.set_facecolor(BG)

    for _, row in sub.iterrows():
        trace = row["fps_trace"]
        if trace:
            xs = np.linspace(0, 100, len(trace))
            ax.plot(xs, trace,
                    color=colors.get(row["model"], "#aaaaaa"),
                    linewidth=1.3, alpha=0.85, label=row["model"])
            ax.axhline(np.mean(trace),
                       color=colors.get(row["model"], "#aaaaaa"),
                       linewidth=0.8, linestyle=":", alpha=0.5)

    _ax_style(ax, f'FPS Timeline — "{first_video}"',
              xlabel="Video Progress (%)", ylabel="FPS")
    ax.legend(fontsize=9, facecolor=CARD, edgecolor=GRID_COL, labelcolor=TXT)
    plt.tight_layout()

    path = out_dir / "report_fps_trace.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


# ═══════════════════════════════════════════════════════════════════════════
#  FIGURE 3 — Full per-video breakdown (all videos)
# ═══════════════════════════════════════════════════════════════════════════

def fig_per_video(df: pd.DataFrame, colors: dict, out_dir: Path):
    model_names = list(colors.keys())
    video_names = df["video"].unique().tolist()
    n_v = len(video_names)
    n_m = len(model_names)

    fig, axes = plt.subplots(1, n_v, figsize=(5.5 * n_v, 5), sharey=False)
    fig.patch.set_facecolor(BG)
    fig.suptitle("Predicted vs Ground Truth — All Videos",
                 fontsize=14, fontweight="bold", color=TXT, y=1.02)

    if n_v == 1:
        axes = [axes]

    for ax, video_name in zip(axes, video_names):
        sub = (df[df["video"] == video_name]
               .set_index("model").reindex(model_names))
        gt = sub["ground_truth"].iloc[0]
        bars = ax.bar(range(n_m), sub["predicted"].values, width=0.6, zorder=3,
                      color=[colors[m] for m in model_names])
        ax.axhline(gt, color="#ff1744", linewidth=2.5, linestyle="--",
                   label=f"GT = {gt}", zorder=4)
        for bar, pred in zip(bars, sub["predicted"].values):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + max(0.3, gt * 0.01),
                    str(int(pred)), ha="center", va="bottom",
                    fontsize=10, fontweight="bold", color=TXT)
        ax.set_xticks(range(n_m))
        ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=8)
        ax.legend(fontsize=8, facecolor=CARD, edgecolor=GRID_COL, labelcolor=TXT)
        _ax_style(ax, video_name, ylabel="Count")

    plt.tight_layout(pad=1.5)
    path = out_dir / "report_per_video.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


# ═══════════════════════════════════════════════════════════════════════════
#  CSV + JSON EXPORT
# ═══════════════════════════════════════════════════════════════════════════

def save_results(rows: list[dict], out_dir: Path):
    # ── raw JSON (สำหรับ re-run chart ใหม่โดยไม่ต้อง evaluate ซ้ำ) ──
    raw_path = out_dir / "results_raw.json"
    with open(raw_path, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    # ── CSV detail ────────────────────────────────────────────────────
    export_cols = [c for c in rows[0].keys() if c != "fps_trace"]
    df_export = pd.DataFrame(rows)[export_cols]
    df_export.to_csv(out_dir / "results_detail.csv",
                     index=False, encoding="utf-8-sig")

    # ── CSV summary per model ─────────────────────────────────────────
    df_all = pd.DataFrame(rows)
    summary = df_all.groupby("model").agg(
        Count_Accuracy_mean = ("count_acc",  "mean"),
        Count_Accuracy_std  = ("count_acc",  "std"),
        Abs_Error_mean      = ("abs_error",  "mean"),
        Abs_Error_max       = ("abs_error",  "max"),
        Overcount_cases     = ("error", lambda x: (x > 0).sum()),
        Undercount_cases    = ("error", lambda x: (x < 0).sum()),
        Exact_cases         = ("error", lambda x: (x == 0).sum()),
        FPS_mean            = ("fps_mean",   "mean"),
        FPS_worst5pct_mean  = ("fps_p5",     "mean"),
        Avg_Confidence_pct  = ("avg_conf",   "mean"),
    ).round(2)
    summary.to_csv(out_dir / "results_summary.csv", encoding="utf-8-sig")

    return df_all, summary


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="PORKCHOP — Model Evaluator")
    parser.add_argument("--skip-eval", action="store_true",
                        help="โหลดผลจาก results_raw.json แทนการรัน evaluation ใหม่")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Evaluate or Load cache ─────────────────────────────────────────
    cache_path = OUTPUT_DIR / "results_raw.json"

    if args.skip_eval:
        if not cache_path.exists():
            sys.exit(f"ไม่พบ {cache_path} — รันโดยไม่ใส่ --skip-eval ก่อน")
        print(f"โหลดจาก cache: {cache_path}")
        with open(cache_path, encoding="utf-8") as f:
            rows = json.load(f)
    else:
        print("PORKCHOP — Model Evaluation Tool")
        print(f"Models : {list(MODELS.keys())}")
        print(f"Videos : {list(VIDEOS.keys())}")
        print(f"Output : {OUTPUT_DIR.resolve()}\n")
        rows = run_evaluation(MODELS, VIDEOS, PARAMS)
        if not rows:
            sys.exit("\n⚠  ไม่มีข้อมูล — ตรวจสอบ path ของ model และวิดีโอ")

    # ── Build DataFrame ────────────────────────────────────────────────
    df_all, summary = save_results(rows, OUTPUT_DIR)

    model_names = df_all["model"].unique().tolist()
    colors = {m: MODEL_COLORS[i % len(MODEL_COLORS)]
              for i, m in enumerate(model_names)}

    # ── Print summary table ────────────────────────────────────────────
    print(f"\n{'═'*68}")
    print("  SUMMARY")
    print(f"{'═'*68}")
    print(summary.T.to_string())
    print(f"{'═'*68}")

    # ── Generate charts ────────────────────────────────────────────────
    print("\nกำลังสร้าง charts...")
    p1 = fig_overview(df_all, colors, OUTPUT_DIR)
    p2 = fig_fps_trace(df_all, colors, OUTPUT_DIR)
    p3 = fig_per_video(df_all, colors, OUTPUT_DIR)

    print(f"\n✓ เสร็จสิ้น — ไฟล์ทั้งหมดอยู่ใน  {OUTPUT_DIR.resolve()}")
    print(f"  {p1.name}")
    print(f"  {p2.name}")
    print(f"  {p3.name}")
    print(f"  results_detail.csv")
    print(f"  results_summary.csv")
    print(f"  results_raw.json  ← ใช้ --skip-eval เพื่อ re-plot โดยไม่ต้อง evaluate ใหม่")


if __name__ == "__main__":
    main()