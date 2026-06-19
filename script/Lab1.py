#==========================
#      Lab 1
#==========================
#Import library
import cv2
import numpy as np
from ultralytics import YOLO
from subfunction import *

#Configure Paths
model_path = "model/best.pt"
image_path = "image/1.jpg"

# Perform object detection & draw bounding box
conf_threshold=0.5
results = ObjectDetectionImage(model_path, image_path,conf_threshold )
image_with_boxes = drawBoxes(image_path, results)

# Display result
cv2.imshow("YOLO Detection", image_with_boxes)

# Close window using ESC
while True:
    key = cv2.waitKey(1)
    if key == 27:
        cv2.destroyAllWindows()
        break
