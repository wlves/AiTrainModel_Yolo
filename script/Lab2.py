#===========================
#       Lab 2
#===========================

#Import library
from ultralytics import YOLO
import cv2
import numpy as np
from subfunction import *

#Configure Paths
model_path = "model/yolo11n.pt"
image_path = "image/person.jpg"

# Perform object detection & draw bounding box
#target_classes = ['person']          #Specific 1 Class
target_classes = ['person','clock']  # Specific N Classes
conf_threshold=0.3
results = ObjectDetectionImage(model_path, image_path, conf_threshold)
image_with_boxes, counts = drawBoxes_specific(image_path, results, target_classes)

# Display result
print("Class & Number of Object ", counts)
cv2.imshow("YOLO Detection", image_with_boxes)

# Close window with ESC
while True:
    key = cv2.waitKey(1)           
    if key == 27:
        cv2.destroyAllWindows()
        break
