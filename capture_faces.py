import cv2
import os

# Create folder if not exists
folder = "known_faces"
if not os.path.exists(folder):
    os.makedirs(folder)

# Enter person name
name = input("Enter person name: ")

cap = cv2.VideoCapture(0)

count = 1

while True:
    ret, frame = cap.read()

    if not ret:
        break

    cv2.imshow("Capture Face", frame)

    key = cv2.waitKey(1)

    # Press S to save image
    if key == ord('s'):
        filename = f"{folder}/{name}_{count}.jpg"
        cv2.imwrite(filename, frame)
        print("Saved:", filename)
        count += 1

    # Press ESC to exit
    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()