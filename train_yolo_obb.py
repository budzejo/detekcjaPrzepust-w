from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolo11s-obb.pt")

    model.train(
        data=r"C:\Users\bazej\Desktop\Inzynierka\yolo_dataset_wszystkie_23_kafle\data.yaml",
        epochs=120,
        patience=30,
        imgsz=1024,
        batch=8,
        device=0,
        degrees=30.0,  # bezpieczny zakres obrotu dla OBB
        flipud=0.5,  # odbicie pionowe
        fliplr=0.5,  # odbicie poziome
        mosaic=0.5,
        project=r"C:\Users\bazej\Desktop\Inzynierka\wyniki_yolo",
        name="eksperyment_small_wszystkie_23_kafle",
    )
