import cv2
import os
import glob

# สามารถใส่เป็นโฟลเดอร์ หรือใส่เป็นชื่อไฟล์วิดีโอตรงๆ แบบนี้ได้เลยครับ
video_folder = r"C:\Users\Fushichou_B\Downloads\กล้องทางเข้า"  

def batch_videos_to_frames(video_folder, output_folder, frame_step=30):
    """
    ฟังก์ชันหั่นวิดีโอ (รองรับทั้งการส่งโฟลเดอร์ และการส่งไฟล์เดี่ยว)
    :param video_folder: โฟลเดอร์ที่เก็บไฟล์วิดีโอ หรือ พาธไฟล์วิดีโอเดี่ยว
    :param output_folder: โฟลเดอร์ปลายทางที่จะเก็บภาพ
    :param frame_step: จะเก็บทุกๆ กี่เฟรม
    """
    # 1. สร้างโฟลเดอร์ปลายทางถ้ายังไม่มี
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"สร้างโฟลเดอร์หลัก '{output_folder}' เรียบร้อยแล้ว\n")

    # 2. ตรวจสอบพาธและค้นหาไฟล์วิดีโอ
    video_files = []
    
    # ถ้าพาธที่ส่งมาเป็นไฟล์เดี่ยวๆ ให้ใส่ในลิสต์เตรียมทำงานได้เลย
    if os.path.isfile(video_folder):
        video_files.append(video_folder)
    else:
        # ถ้าเป็นโฟลเดอร์ ให้ค้นหาไฟล์วิดีโอทั้งหมดด้านใน
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv']
        for ext in video_extensions:
            video_files.extend(glob.glob(os.path.join(video_folder, ext)))

    # ถ้าค้นหาแล้วไม่เจออะไรเลย
    if not video_files:
        print(f"Error: ไม่พบไฟล์วิดีโอในพาธ '{video_folder}' เลย กรุณาตรวจสอบพาธไฟล์")
        return

    print(f"====== พบวิดีโอทั้งหมด {len(video_files)} ไฟล์ กำลังเริ่มทำงาน ======")

    # 3. ลูปทำงานทีละวิดีโอ
    for video_path in video_files:
        # ดึงเฉพาะชื่อไฟล์วิดีโอออกมา (ตัดนามสกุลออก) เพื่อเอามาใช้ตั้งชื่อรูป
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"ข้าม: ไม่สามารถเปิดไฟล์ {video_path} ได้")
            continue

        frame_count = 0
        saved_count = 0

        print(f"กำลังทำงาน: {video_name} ...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # เช็กสเต็ปเฟรม
            if frame_count % frame_step == 3:
                # แก้ปัญหาทับกัน: เอาชื่อวิดีโอมารวมกับเลขเฟรม 
                file_name = f"output {video_name}_frame_{saved_count:06d}.jpg"
                output_path = os.path.join(output_folder, file_name)
                
                cv2.imwrite(output_path, frame)
                saved_count += 1
                
            frame_count += 1

        cap.release()
        print(f"   └─ ดึงภาพสำเร็จ! ได้ทั้งหมด {saved_count} ภาพ")

    print("\nเสร็จสิ้นภารกิจทั้งหมดเรียบร้อยแล้ว!")
    print(f"ภาพทั้งหมดรวมกันอยู่ในโฟลเดอร์: '{output_folder}'")

# --- สั่งให้โปรแกรมทำงาน ---
batch_videos_to_frames(video_folder, output_folder='extracted_images', frame_step=30)