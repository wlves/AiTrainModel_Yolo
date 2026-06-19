#===========================
#       Lab 5
#===========================

#Import library
from ultralytics import YOLO
import cv2
import numpy as np
from subfunction import *

roi_points = np.array([[434, 127], [456, 436], [821, 421], [785, 66]])  #Set ROI



#Configure  Paths
model_path = "model/yolo11n.pt"
#video_path = "vdo/test.mp4" 
video_path=0    #if connect to webcam


#Perform object detection & bounding box on VDO
conf_threshold=0.5
target_classes = ['person']  # specific 1 class
for frame, results in ObjectDetectionVDO(model_path, video_path, conf_threshold):
    image_with_boxes, target_count = drawBoxes_from_frame_detect(frame, results, target_classes, roi_points)
   
    #display result
    cv2.imshow("YOLO VDO Detection", image_with_boxes)

    #--------------------------------------------------------
    #You can do something here if there is object inside ROI 
    if target_count > 3:
        print("OVER")
    
    #--------------------------------------------------------


    if cv2.waitKey(1) == 27:
        break
cv2.destroyAllWindows()