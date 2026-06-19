
# This code is used to find the coordinate of ROI
# Press S


import cv2
import os
from datetime import datetime

# Select source
video_source = 'vdo/test.mp4' 

cap = cv2.VideoCapture(video_source)

if not cap.isOpened():
    raise IOError(f"Cannot open video source: {video_source}")

save_dir = "snapshots"
os.makedirs(save_dir, exist_ok=True)

print("Press S to snap a frame. Press ESC to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Snap App", frame)
    key = cv2.waitKey(1)

    if key == ord('s'):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = os.path.join(save_dir, f"snap_{timestamp}.jpg")
        cv2.imwrite(filename, frame)
        print(f"Saved: {filename}")

    elif key == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()