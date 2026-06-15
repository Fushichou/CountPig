import os
import shutil
from ultralytics import YOLO

# 1. ตั้งค่าเส้นทางโฟลเดอร์
IMAGE_DIR = "D:\\CountPIG\\porkchop\\code\\dataset\\train\\images" 
OUTPUT_DIR = "D:\\CountPIG\\porkchop\\humannoie"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. โหลดโมเดลของคุณ
model = YOLO("D:\\CountPIG\\porkchop\\code\\runs\\detect\\Models_Version_11_maybe_final\\weights\\best.pt")

HUMAN_CLASS_ID = 1 

results = model.predict(source=IMAGE_DIR, conf=0.25, save=False)

wrong_count = 0
for r in results:
    # ดึง Class ID ทั้งหมดที่โมเดลเจอในภาพนี้ออกมา
    detected_classes = r.boxes.cls.int().tolist()
    
    # ถ้าในภาพนั้น โมเดลทายว่าเจอ "human" (คลาส 1)
    if HUMAN_CLASS_ID in detected_classes:
        img_path = r.path
        img_name = os.path.basename(img_path)
        
        # คัดลอกภาพนั้นไปยังโฟลเดอร์เป้าหมายเพื่อรอการตรวจสอบ
        shutil.copy(img_path, os.path.join(OUTPUT_DIR, img_name))
        wrong_count += 1

print(f"--- ตรวจสอบเสร็จสิ้น! ---")
print(f"เจอภาพที่โมเดลทายว่าเป็น 'คน' ทั้งหมด {wrong_count} ภาพ")
print(f"ตรวจสอบภาพทั้งหมดได้ที่โฟลเดอร์: {OUTPUT_DIR}")