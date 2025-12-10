import cv2
import numpy as np
import os

dataset_path = "dataset"
trainer_path = "trainer"

os.makedirs(trainer_path, exist_ok=True)

faces = []
labels = []
label_ids = {}
current_id = 0

for person_name in os.listdir(dataset_path):
    person_path = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_path):
        continue

    if person_name not in label_ids:
        label_ids[person_name] = current_id
        current_id += 1

    label = label_ids[person_name]

    for image_name in os.listdir(person_path):
        image_path = os.path.join(person_path, image_name)
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        faces.append(img)
        labels.append(label)

if len(faces) == 0:
    raise Exception("❌ No images found. Run capture_images.py first!")

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.train(faces, np.array(labels))

recognizer.save("trainer/trainer.yml")

print("✅ Training complete. Model saved in trainer/trainer.yml")
print("✅ Labels:", label_ids)

