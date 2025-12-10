import cv2

# Try different indices if 0 doesn't work
for i in range(3):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
    if cap.isOpened():
        print(f"Camera opened with index {i}")
        ret, frame = cap.read()
        if ret:
            cv2.imshow("Test Camera", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        cap.release()
        break
    else:
        print(f"Cannot open camera with index {i}")
