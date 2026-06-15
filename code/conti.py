import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO(r"D:\CountPIG\porkchop\code\runs\detect\Models_Version_11_maybe_final\weights\last.pt")
    model.train(resume=True)