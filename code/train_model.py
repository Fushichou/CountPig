import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('yolo11m.pt')
    model.train(
        data=r'D:\CountPIG\porkchop\code\datasetver2\data.yaml',

        # --- Core ---
        epochs=150,    
        imgsz=640,
        batch=6,
        workers=4,
        amp=True,
        cache=True,

        # --- Optimizer ---
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,

        # --- Augmentation ---
        hsv_h=0.015,
        hsv_s=0.7,           # เพิ่มจาก 0.5 → หลากหลายแสงในฟาร์มมากขึ้น
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.3,
        shear=2.0,           # ✅ เพิ่ม — หมูเดินเอียงๆ
        perspective=0.0001,  # ✅ เพิ่ม — มุมกล้องต่างๆ
        fliplr=0.5,
        flipud=0.0,
        mosaic=1.0,
        mixup=0.05,          # เพิ่มนิดนึงจาก 0.0 → generalize ดีขึ้น
        copy_paste=0.1,
        erasing=0.4,         # ✅ เพิ่ม — จำลองหมูถูกบังบางส่วน
        rect=False,

        # --- Training strategy ---
        pretrained=True,
        patience=30,
        close_mosaic=15,     # เพิ่มจาก 10
        device=0,

        # --- Precision & FP reduction ---
        cls=2.0,
        label_smoothing=0.1,
        fraction=1.0,
        overlap_mask=True,

        # --- Output ---
        name="ModelVersion12",
        val=True,
        plots=True,
        save=True,
        save_period=10,      # ✅ save checkpoint ทุก 10 epoch กัน interrupt
    )