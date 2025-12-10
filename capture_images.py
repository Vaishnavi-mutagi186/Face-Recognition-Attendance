import cv2
import os

name = input("Enter your name: ").strip()

dataset_path = "dataset"
person_path = os.path.join(dataset_path, name)
os.makedirs(person_path, exist_ok=True)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)


if not cap.isOpened():
    print("❌ Camera not opening")
    exit()

count = 0
print("✅ Camera opened. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Frame not captured")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    cv2.imshow("Face Capture", frame)

    if count < 30:
        cv2.imwrite(f"{person_path}/{count}.jpg", gray)
        count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"✅ Saved {count} images in {person_path}")
