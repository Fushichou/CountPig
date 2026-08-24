from ultralytics import YOLO

model = YOLO("best.pt")

results = model.predict(
source="unlabeled_images",
conf=0.25,
save=False,
save_txt=True,
save_conf=True,
project="runs",
name="pig_predict"
)

print("Prediction Complete")
