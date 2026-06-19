import cv2
import numpy as np

# Load image to select points on (ตัวอย่างภาพหรือ snapshot จากวิดีโอ)
image = cv2.imread("snapshots/31.jpg")  # ใช้ภาพที่ต้องการ หรือจับจากกล้อง

selected_points = []

def mouse_callback(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(selected_points) < 4:
            selected_points.append((x, y))
            print(f"Point {len(selected_points)}: ({x}, {y})")

# สร้างหน้าต่างและลง callback
cv2.namedWindow("Select 4 ROI Points")
cv2.setMouseCallback("Select 4 ROI Points", mouse_callback)

while True:
    temp_image = image.copy()

    for i, pt in enumerate(selected_points):
        cv2.circle(temp_image, pt, 5, (0, 255, 0), -1)
        cv2.putText(temp_image, f"P{i+1}", (pt[0] + 5, pt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    if len(selected_points) == 4:
        roi_polygon = np.array(selected_points, np.int32)
        cv2.polylines(temp_image, [roi_polygon], isClosed=True, color=(255, 0, 0), thickness=2)
        cv2.putText(temp_image, "Press S to save ROI", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Select 4 ROI Points", temp_image)
    key = cv2.waitKey(1)
    if key == ord("s") and len(selected_points) == 4:
        break
    elif key == 27:
        break

cv2.destroyAllWindows()

if len(selected_points) == 4:
    formatted_points = [list(pt) for pt in selected_points]
    print("Selected ROI Points:", ", ".join(str(pt) for pt in formatted_points))
else:
    print("ROI selection incomplete.")