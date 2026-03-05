from ultralytics import YOLO

def run_validation():
    model = YOLO("runs/detect/train3/weights/best.pt")

    metrics = model.val(
        data="data.yaml",
        conf=0.15,
        iou=0.6
    )

    print("mAP50:", metrics.box.map50)
    print("mAP50-95:", metrics.box.map)
    print("Precision:", metrics.box.mp)
    print("Recall:", metrics.box.mr)


if __name__ == "__main__":
    run_validation()