import cv2
import os

name = input("Enter Person Name: ")

path = f"dataset/{name}"
os.makedirs(path, exist_ok=True)

cap = cv2.VideoCapture(0)

count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("Capture Faces", frame)

    count += 1

    cv2.imwrite(f"{path}/{count}.jpg", frame)

    if count >= 50:
        break

    if cv2.waitKey(100) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print("Images Captured Successfully")