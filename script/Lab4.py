#===========================
#       Lab 4
#===========================

#Import library
from ultralytics import YOLO
import cv2
import numpy as np
from subfunction import *


# Configure Paths
model_path = "model/best.pt"
#video_path = "vdo/test.mp4"  
video_path=0                  #if using webcam


# Perform object detection & bounding box on VDO
conf_threshold=0.5
for frame, results in ObjectDetectionVDO(model_path, video_path, conf_threshold):
    image_with_boxes = drawBoxes_from_frame(frame, results)
    
    #Display result
    cv2.imshow("YOLO VDO Detection", image_with_boxes)

    key = cv2.waitKey(1)
    if key == 27:  # press ESC to close window
        break

cv2.destroyAllWindows()