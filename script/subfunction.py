from ultralytics import YOLO
import cv2
import numpy as np

#Object detection IMAGE.
def ObjectDetectionImage(model_path, image_path, conf_threshold):
    model = YOLO(model_path)
    results = model(image_path, conf=conf_threshold)
    return results

#Draw bounding boxes.
def drawBoxes(image_path, results):

    image = cv2.imread(image_path)
    box_color=(0, 255, 0)
    thickness=1
    font_scale=0.5

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0]) * 100
        class_id = int(box.cls[0])
        label_name = results[0].names[class_id]
        label_text = f"{label_name} {conf:.1f}%"

        # Draw bounding box
        cv2.rectangle(image, (x1, y1), (x2, y2), box_color, thickness)

        # Draw label background and label text
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw + 5, y1), box_color, -1)
        cv2.putText(image, label_text, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

    return image

#Draw bounding boxes on specific object & return number of object
def drawBoxes_specific(image_path, results, target_classes):

    image = cv2.imread(image_path)
    box_color=(0, 255, 0)
    thickness=1
    font_scale=0.5
    class_counts = {}

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        label_name = results[0].names[class_id]

        # Filter by target classes
        if target_classes and label_name not in target_classes:
            continue

        class_counts[label_name] = class_counts.get(label_name, 0) + 1
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0]) * 100
        label_text = f"{label_name} {conf:.1f}%"

        # Draw box and label
        cv2.rectangle(image, (x1, y1), (x2, y2), box_color, thickness)
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw + 5, y1), box_color, -1)
        cv2.putText(image, label_text, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

    return image, class_counts

#Object detection VDO
def ObjectDetectionVDO(model_path, video_path, conf_threshold):
   
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(source=frame, conf=conf_threshold)
        yield frame, results  # Send both the raw image and the result back to main

    cap.release()

#Draw boxes
def drawBoxes_from_frame(frame, results):
    image = frame.copy()
    box_color=(0, 255, 0)
    thickness=1
    font_scale=0.5

    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0]) * 100
        class_id = int(box.cls[0])
        label_name = results[0].names[class_id]
        label_text = f"{label_name} {conf:.1f}%"

        cv2.rectangle(image, (x1, y1), (x2, y2), box_color, thickness)
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw + 5, y1), box_color, -1)
        cv2.putText(image, label_text, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

    return image

# Set the ROI
def is_box_inside_roi(x1, y1, x2, y2, roi_polygon):
    box_center = ((x1 + x2) // 2, (y1 + y2) // 2)
    return cv2.pointPolygonTest(roi_polygon, box_center, False) >= 0


#Draw bounding boxes & find the number of object in ROI
def drawBoxes_from_frame_detect(frame, results, target_classes, roi_x ):
    image = frame.copy()
    cv2.polylines(image, [roi_x], isClosed=True, color=(255, 0, 0), thickness=2)
    box_color=(0, 255, 0)
    thickness=1
    font_scale=0.5

    target_count = 0

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        label_name = results[0].names[class_id]

        if label_name not in target_classes:
            continue

        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0]) * 100

        if is_box_inside_roi(x1, y1, x2, y2, roi_x):
            target_count += 1
            label_text = f"{label_name} {conf:.1f}%"
            cv2.rectangle(image, (x1, y1), (x2, y2), box_color, thickness)
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
            cv2.rectangle(image, (x1, y1 - th - 10), (x1 + tw + 5, y1), box_color, -1)
            cv2.putText(image, label_text, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

    count_text = f"{target_classes[0]} in ROI: {target_count}"
    cv2.putText(image, count_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    return image, target_count