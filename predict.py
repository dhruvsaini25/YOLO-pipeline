from ultralytics import YOLO

# Load trained model
model = YOLO("runs/detect/train/weights/best.pt")

# Run prediction on one image
results = model("dataset/valid/images/const-crane.jpg", save=True)