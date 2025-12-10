import cv2
import os
import pandas as pd
from datetime import datetime

# Load trained LBPH model
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read("trainer/trainer.yml")

# Load Haar cascade for face detection
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# Dynamically create labels from dataset folder
labels = {}
id = 0
for person in os.listdir("dataset"):
    labels[person] = id
    id += 1

# Reverse mapping: numeric label -> person name
names = {v: k for k, v in labels.items()}

# List to store attendance
attendance = []

# Open camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Camera not opening")
    exit()

print("✅ Camera started. Press Q to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face_img = gray[y:y+h, x:x+w]
        label, confidence = recognizer.predict(face_img)

        if confidence < 80:
            name = names.get(label, "Unknown")
            time = datetime.now().strftime("%H:%M:%S")
            attendance.append([name, time])
            cv2.putText(frame, name, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        else:
            cv2.putText(frame, "Unknown", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.rectangle(frame, (x, y), (x+w, y+h), (255,0,0), 2)

    cv2.imshow("Face Attendance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()

# Save attendance to CSV
df = pd.DataFrame(attendance, columns=["Name", "Time"])
df.drop_duplicates(subset=["Name"], inplace=True)
df.to_csv("attendance.csv", index=False)

print("✅ Attendance saved to attendance.csv")
