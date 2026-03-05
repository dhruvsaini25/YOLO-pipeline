from ultralytics import YOLO

def train_model():

    model = YOLO("yolov8s.pt")

    model.train(
        data="data.yaml",
        epochs=60,
        imgsz=640,
        batch=8,
        cos_lr=True,
        patience=15,

        # Key changes:
        degrees=20,
        shear=5,
        perspective=0.0005,
        fliplr=0.5,
        mosaic=1.0,
        close_mosaic=20
    )

if __name__ == "__main__":
    train_model()