# LS OBB Predictor 🐷

สคริปต์ Python สำหรับรัน YOLO OBB Model อัตโนมัติบน Label Studio  
รัน inference บนภาพทุกงานที่ยัง **ไม่** ได้ Annotate และอัปโหลด Predictions กลับไปยัง Label Studio

---

## 📋 ความต้องการของระบบ

| รายการ | รายละเอียด |
|---|---|
| Python | 3.10 หรือใหม่กว่า |
| GPU (แนะนำ) | CUDA-compatible GPU สำหรับความเร็ว |
| Label Studio | เวอร์ชันใดก็ได้ที่มี API |
| โมเดล YOLO | ไฟล์ `.pt` OBB (Oriented Bounding Box) |

---

## 🚀 วิธีติดตั้งและใช้งาน

### ขั้นตอนที่ 1 — ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

> หากใช้ GPU (CUDA) ให้ติดตั้ง PyTorch ตาม GPU ของคุณจาก https://pytorch.org/get-started/locally/

---

### ขั้นตอนที่ 2 — แก้ไข Configuration ในสคริปต์

เปิดไฟล์ `ls_obb_predictor.py` และแก้ไขส่วน `USER CONFIGURATION`:

```python
# ============================================================
#  USER CONFIGURATION  (แก้ไขตรงนี้ก่อนใช้งาน)
# ============================================================

LABEL_STUDIO_URL   = "https://your-labelstudio.example.com"  # ← ใส่ URL ของ Label Studio
LABEL_STUDIO_TOKEN = "YOUR_API_TOKEN_HERE"                    # ← ใส่ API Token
PROJECT_ID         = 52                                        # ← ใส่ Project ID
YOLO_MODEL_PATH    = r"C:\path\to\your\best_obb.pt"           # ← ใส่ Path ของโมเดล
```

#### วิธีหา API Token ของ Label Studio:
1. เข้า Label Studio → คลิกที่ **ชื่อผู้ใช้** มุมบนขวา
2. เลือก **Account & Settings**
3. ไปที่แท็บ **Access Token**
4. คัดลอก Token มาใส่

#### วิธีหา Project ID:
- เปิด Project ใน Label Studio แล้วดู URL เช่น `https://...labelstudio.../projects/52/` → Project ID คือ `52`

---

### ขั้นตอนที่ 3 — ปรับแต่ง Class Names (ถ้าจำเป็น)

ตั้งค่าชื่อ Class ให้ตรงกับโมเดลของคุณ:

```python
CLASS_NAMES = ["Pig"]       # ← แก้ให้ตรงกับ class ของโมเดล เรียงตาม index (0, 1, 2...)
```

---

### ขั้นตอนที่ 4 — รันสคริปต์

```bash
python ls_obb_predictor.py
```

---

## ⚙️ ค่า Configuration ทั้งหมด

| ตัวแปร | คำอธิบาย | ค่าเริ่มต้น |
|---|---|---|
| `LABEL_STUDIO_URL` | URL ของ Label Studio | - |
| `LABEL_STUDIO_TOKEN` | API Token | - |
| `PROJECT_ID` | Project ID | 52 |
| `YOLO_MODEL_PATH` | Path ของไฟล์โมเดล `.pt` | - |
| `CONFIDENCE_THRESHOLD` | ค่า confidence ขั้นต่ำ | 0.25 |
| `CLASS_NAMES` | รายชื่อ class ตามลำดับ index | `["Pig"]` |
| `MODEL_VERSION_TAG` | ชื่อ version ที่แสดงใน Label Studio | `"YOLO_OBB_Predictor_v1"` |

---

## 🛡️ ความปลอดภัย

สคริปต์จะ **ไม่แตะ** งานที่มีการ Annotate แล้ว:
- ข้ามงานที่มี `total_annotations > 0`
- ข้ามงานที่ `is_labeled = True`

Predictions จะถูกอัปโหลดเป็น **draft predictions** ใน Label Studio เท่านั้น ไม่ใช่ final annotations

---

## 📂 โครงสร้างไฟล์

```
ls_obb_predictor/
├── ls_obb_predictor.py   ← สคริปต์หลัก
├── requirements.txt       ← รายการ dependencies
├── README.md              ← คู่มือการใช้งาน (ไฟล์นี้)
└── image_cache/           ← สร้างอัตโนมัติสำหรับเก็บภาพที่ดาวน์โหลด
```

---

## 🐛 แก้ปัญหาที่พบบ่อย

**`[ERROR] Model not found`**
→ ตรวจสอบ path ของโมเดล ใช้ `r"..."` หรือ `/` แทน `\` ใน Windows

**`HTTP 401`**
→ API Token ไม่ถูกต้องหรือหมดอายุ ไปสร้างใหม่ใน Label Studio

**`HTTP 404 on image download`**
→ ตรวจสอบว่า Label Studio URL ถูกต้อง และ Token มีสิทธิ์เข้าถึง project

**`CUDA out of memory`**
→ ลองลด batch size หรือใช้ CPU โดยเพิ่ม `device='cpu'` ใน `model(...)` call
