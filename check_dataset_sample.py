import os, random
import cv2
import numpy as np

img_dir = r"C:\Users\bazej\Desktop\Inzynierka\yolo_dataset_wszystkie_23_kafle\images\train"
lbl_dir = r"C:\Users\bazej\Desktop\Inzynierka\yolo_dataset_wszystkie_23_kafle\labels\train"

non_empty = [f for f in os.listdir(lbl_dir) if os.path.getsize(os.path.join(lbl_dir, f)) > 0]
sample = random.choice(non_empty)

img_path = os.path.join(img_dir, sample.replace(".txt", ".png"))
lbl_path = os.path.join(lbl_dir, sample)

img = cv2.imread(img_path)
H, W, _ = img.shape

with open(lbl_path) as f:
    for line in f:
        parts = list(map(float, line.strip().split()))
        pts = np.array(parts[1:], dtype=np.float32).reshape(4, 2)
        pts[:, 0] *= W
        pts[:, 1] *= H
        cv2.polylines(img, [pts.astype(np.int32)], isClosed=True, color=(0, 0, 255), thickness=2)

cv2.imwrite("test_ramki_obb.png", img)
print(f"Zapisano podgląd dla {sample} -> otwórz test_ramki_obb.png")