#===========================
#       Lab 3
#===========================

#Import library
from ultralytics import YOLO
import cv2
import numpy as np
from subfunction import *

#Configure Paths
model_path = "model/yolo11n.pt"
image_path = "image/horse.jpg"

# Perform object detection & draw bounding box
#target_classes = ['person']          #Specific 1 Class
target_classes = ['horse','person']  # Specific N Classes
conf_threshold=0.3
results = ObjectDetectionImage(model_path, image_path, conf_threshold)
image_with_boxes, counts = drawBoxes_specific(image_path, results, target_classes)


#========================================================
# Counting the objects 
Object=counts
num_person = Object.get('person', 0)
print("The number of person is ",num_person)
num_horse = Object.get('horse', 0)
print("The number of horse is ",num_horse)
#========================================================

# Display result
cv2.imshow("YOLO Detection", image_with_boxes)


while True:
    key = cv2.waitKey(1)            # Close window with ESC
    if key == 27:
        cv2.destroyAllWindows()
        break
