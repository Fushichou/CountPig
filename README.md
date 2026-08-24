# PORKCHOP (CountPIG) 🐷🎯

**PORKCHOP (CountPIG)** เป็นระบบ AI Computer Vision แบบครบวงจรสำหรับการตรวจจับ (Detection), ติดตาม (Tracking), และนับจำนวนสุกร (Pig Counting) อัตโนมัติจากกล้องวงจรปิด/วิดีโอมุมมองด้านบน (Top-Down CCTV) พร้อมชุดเครื่องมือจัดการ Data Pipeline, การฝึกโมเดล YOLO, การประเมินผล (Model Evaluation) และการทำ Auto-Annotation เชื่อมต่อกับ Label Studio

---

## 🌟 ฟีเจอร์หลัก (Key Features)

1. **Real-time Detection & Multi-Object Tracking (MOT)**:
   - รองรับโมเดล YOLO ทั้งแบบ **HBB (Horizontal Bounding Box)** และ **OBB (Oriented Bounding Box)** (เช่น YOLOv8, YOLO11, YOLO26)
   - ผสานระบบติดตามวัตถุ **ByteTrack** และ **BoT-SORT** เพื่อความแม่นยำสูง แม้ในสภาพแวดล้อมที่สุกรอยู่รวมกันหนาแน่น (Dense Pen / Crowded)
   - ระบบ **Spatial State Correction & Appearance Matching**: จดจำและเชื่อมต่อ Track-ID อัตโนมัติเมื่อหมูถูกบังหรือหลุดเฟรมชั่วคราว ป้องกันการนับซ้ำ (Double Counting)

2. **Interactive Counting Zone & Live Enhancement**:
   - ปรับแต่งพื้นที่นับ (ROI Zone) ได้แบบ Real-time ผ่าน OpenCV Trackbar
   - ปรับแต่งภาพสดก่อนประมวลผล (Brightness, Contrast, Sharpness, Hue) เพื่อรองรับสภาพแสงน้อยหรือแสงสะท้อน
   - มีทั้งโหมด Lightweight Headless / Mini HUD (`PIGCOUNTOR3.py`) และ GUI Desktop Application ด้วย Tkinter (`dubblemodel.py`)

3. **Label Studio ML Backend & Auto-Labeling**:
   - สคริปต์รัน OBB Inference อัตโนมัติเพื่อสร้าง Draft Annotation บน Label Studio (`v1rocket/ls_obb_predictor.py`)
   - ระบบ ML Backend Server (Docker + Ngrok) เชื่อมต่อตรงกับ Label Studio รองรับ Auto-Submit Annotation

4. **Training & Model Evaluation Pipeline**:
   - สคริปต์สกัดเฟรมวิดีโอเพื่อเตรียม Dataset (`code/imagemake.py`)
   - สคริปต์เทรนโมเดล YOLO พร้อม Data Augmentation เฉพาะสำหรับกล้องมุมสูง (`code/train.py`)
   - ระบบประเมินและเปรียบเทียบโมเดลหลายตัวบนเคสทดสอบต่างๆ (Normal, Low Light, Crowded, Fast) พร้อม Export กราฟและรายงาน CSV (`code/testmodels.py`)

---

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

```text
porkchop/
├── code/
│   ├── PIgCountor.py                 # สคริปต์ตรวจจับและนับหมูเวอร์ชันหลัก (ByteTrack/BoT-SORT + Interactive HUD)
│   ├── PIGCOUNTOR2.py                # สคริปต์นับหมูเวอร์ชันปรับแต่ง Mini HUD
│   ├── PIGCOUNTOR3.py                # สคริปต์นับหมูเวอร์ชัน optimized สำหรับความแม่นยำสูง (95-100%)
│   ├── dubblemodel.py                # ระบบนับหมูแบบ GUI (Tkinter + Video Player)
│   ├── train.py                      # สคริปต์เทรนโมเดล YOLO
│   ├── testmodels.py                 # สคริปต์ประเมินและเปรียบเทียบประสิทธิภาพโมเดล (Benchmark)
│   ├── imagemake.py                  # สคริปต์สกัดภาพจากวิดีโอ (Batch Video to Frames)
│   ├── labelconnecttion.py           # Label Studio ML Backend API (Flask/Gunicorn)
│   ├── labelconnecttion_auto_submit.py
│   ├── Dockerfile                    # Dockerfile สำหรับ ML Backend
│   ├── docker-compose.yml            # Docker Compose พร้อม Ngrok Service
│   └── requirements.txt              # รายการ Library ที่จำเป็นสำหรับโฟลเดอร์ code
│
├── v1rocket/
│   ├── ls_obb_predictor.py           # สคริปต์รัน YOLO OBB Inference อัปโหลดไปยัง Label Studio
│   ├── best_obb.pt                   # โมเดล OBB น้ำหนักเริ่มต้น
│   ├── requirements.txt              # Library สำหรับ v1rocket
│   └── README.md                     # คู่มือเฉพาะส่วน v1rocket
│
├── Model/                            # โฟลเดอร์จัดเก็บ Weights ของโมเดล (.pt)
├── eval_results/                     # ผลการประเมินโมเดล (CSV Reports & PNG Charts)
└── README.md                         # คู่มือการใช้งานโปรเจกต์ (ไฟล์นี้)
```

---

## 🛠️ ความต้องการของระบบ (System Requirements)

- **Python**: 3.10 หรือ 3.11
- **GPU (แนะนำ)**: NVIDIA GPU ที่รองรับ CUDA เพื่อการประมวลผล Real-time 30+ FPS (เช่น GTX 1660, RTX 3050/4050 ขึ้นไป)
- **OS**: Windows / Linux / macOS
- **Docker & Docker Compose** (ทางเลือก: กรณีต้องการรัน ML Backend ผ่านคอนเทนเนอร์)

---

## 📦 การติดตั้ง (Installation)

1. **Clone หรือเปิดโฟลเดอร์โปรเจกต์**:
   ```bash
   cd d:/CountPIG/porkchop
   ```

2. **สร้างและเปิดใช้งาน Virtual Environment (แนะนำ)**:
   ```bash
   python -m venv .venv
   # บน Windows:
   .venv\Scripts\activate
   # บน Linux/macOS:
   source .venv/bin/activate
   ```

3. **ติดตั้ง Dependencies**:
   ```bash
   pip install -r code/requirements.txt
   ```
   > 💡 **หมายเหตุ**: หากต้องการใช้งาน CUDA บน GPU ให้ติดตั้ง PyTorch ตามเวอร์ชันของไดรเวอร์ จาก [pytorch.org](https://pytorch.org/get-started/locally/)

---

## 🚀 คู่มือการใช้งาน (Usage Guide)

### 1. การรันระบบตรวจจับและนับสุกร (Pig Counting)

#### 🔹 รันแบบ Real-time Control HUD (แนะนำ):
```bash
python code/PIgCountor.py
```
- **ควบคุมผ่าน Trackbars บนหน้าจอ**:
  - `Zone X`, `Zone Y`, `Zone W`, `Zone H`: ปรับตำแหน่งและขนาดกรอบนับ (ROI Counting Zone)
  - `Brightness`, `Contrast`, `Sharpness`, `Hue`: ปรับแต่งภาพสด
- **ปุ่มคีย์บอร์ด**:
  - กด `Q` เพื่อออกจากโปรแกรม

#### 🔹 รันแบบ Minimal HUD (High Accuracy Mode):
```bash
python code/PIGCOUNTOR3.py
```

#### 🔹 รันผ่าน GUI Desktop App:
```bash
python code/dubblemodel.py
```
- มีหน้าต่างสำหรับเลือกไฟล์วิดีโอ, ปรับความเร็ว (Playback Speed), ปรับตำแหน่งเส้นนับ และแสดงสถิติแบบครบถ้วน

---

### 2. การเทรนโมเดล YOLO (Model Training)

ก่อนเทรน ให้ตรวจสอบไฟล์ config dataset `data.yaml` ให้พร้อม จากนั้นรัน:

```bash
python code/train.py --epochs 150 --batch 8 --model yolo26m.pt
```

**Parameters ที่สำคัญ**:
- `--epochs`: จำนวน Epoch ที่ต้องการเทรน (ค่าเริ่มต้น: 150)
- `--batch`: ขนาด Batch size (ค่าเริ่มต้น: 8)
- `--model`: Base model weights (เช่น `yolo11m.pt`, `yolo26m.pt`)
- `--device`: อุปกรณ์ประมวลผล (`0` สำหรับ GPU หรือ `cpu`)

---

### 3. การประเมินและเปรียบเทียบโมเดล (Model Evaluation)

เปรียบเทียบประสิทธิภาพของโมเดลหลายตัวบนวิดีโอทดสอบหลากหลายเงื่อนไข (Normal, Low Light, Crowded, Fast):

```bash
python code/testmodels.py
```

ผลลัพธ์จะถูกบันทึกไว้ในโฟลเดอร์ `eval_results/`:
- `model_comparison_report.csv`: สรุปตัวเลข Count Accuracy, FPS, MAE, RMSE
- `benchmark_charts.png`: กราฟเปรียบเทียบความแม่นยำและความเร็ว

---

### 4. การเตรียมชุดข้อมูลภาพ (Dataset Extraction)

ตัดแบ่งวิดีโอออกมาเป็นภาพทีละเฟรมสำหรับนำไป Label:

```bash
python code/imagemake.py
```

---

### 5. Label Studio Auto-Annotation

#### แบบรัน Batch Script (OBB Predictor):
สคริปต์จะดึงงานที่ยังไม่ได้ Annotate มารันโมเดล OBB และส่งกลับไปยัง Label Studio เป็น Draft Predictions:
```bash
cd v1rocket
python ls_obb_predictor.py
```

#### แบบรัน ML Backend Server (Docker Compose):
```bash
cd code
docker compose up --build -d
```
พร้อมเปิด Tunnel ผ่าน Ngrok อัตโนมัติเพื่อให้ Label Studio บนคลาวด์เชื่อมต่อไปยัง Local Model Server ได้ทันที

---

## ⚙️ การตั้งค่าหลัก (Key Configurations)

| พารามิเตอร์ | คำอธิบาย | ค่าที่แนะนำ |
|---|---|---|
| `CONF_THRESHOLD` | ค่าความเชื่อมั่นขั้นต่ำในการตรวจจับวัตถุ | `0.45 - 0.50` |
| `IOU_THRESHOLD` | ค่า IoU สำหรับการตัด Bounding Box ซ้ำซ้อน (NMS) | `0.55 - 0.60` |
| `MIN_STABLE_FRAMES` | จำนวนเฟรมที่ต้องตรวจพบก่อนเริ่มนับสิทธิ์ | `2 - 3` เฟรม |
| `TRACKER` | อัลกอริทึมติดตาม (`bytetrack.yaml` หรือ `botsort.yaml`) | `botsort.yaml` (หรือ `bytetrack.yaml` สำหรับเครื่องสเปกประหยัด) |
| `LOST_MEMORY_FRAMES` | ระยะเวลาจำวัตถุที่หลุดเฟรมเพื่อกู้คืน ID | `45 - 120` เฟรม |
| `MATCH_DIST_THRESH` | รัศมีระยะทางสูงสุดในการจับคู่ ID เดิม | `180 - 300` px |

---

## 🛡️ License & Acknowledgements

- ระบบพัฒนาบนพื้นฐานของ [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- เชื่อมต่อกับ [Label Studio](https://labelstud.io/)
- จัดทำสำหรับงานตรวจจับและนับสุกรอัตโนมัติ (Livestock Monitoring & Automation)
