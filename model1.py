from ultralytics import YOLO
import cv2
import os
import numpy as np


INPUT_VIDEO = "Vehicular traffic in Kolkata - YouTube - Google Chrome 2025-10-04 10-08-37.mp4"  
OUTPUT_DIR = "video_output_iou"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_VIDEO_PATH = os.path.join(OUTPUT_DIR, "final_video_with_iou_detections.mp4")


print("Loading models...")
coco_model = YOLO("yolov8s.pt")  
custom_model = YOLO("runs/detect/yolov8s_indian_vehicles_gpu123/weights/best.pt")
print("Models loaded successfully.")


COCO_COLOR = (255, 0, 0)     
CUSTOM_COLOR = (0, 255, 0)    
THICKNESS = 2
FONT_SCALE = 0.6
IOU_THRESHOLD = 0.6  

def calculate_iou(box1, box2):
    """Calculates the Intersection over Union (IoU) of two bounding boxes."""
    x1_inter = max(box1[0], box2[0])
    y1_inter = max(box1[1], box2[1])
    x2_inter = min(box1[2], box2[2])
    y2_inter = min(box1[3], box2[3])
    inter_area = max(0, x2_inter - x1_inter) * max(0, y2_inter - y1_inter)
    box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
    box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = box1_area + box2_area - inter_area
    return inter_area / union_area if union_area > 0 else 0

def process_video(video_path):
    """
    Reads a video, applies de-duplicated object detection on each frame,
    and saves the result as a new video.
    """
   
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Codec for .mp4 file
    out = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height))
    print(f"Processing video... Output will be saved to {OUTPUT_VIDEO_PATH}")

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break 

        frame_count += 1
        print(f"Processing frame {frame_count}...")
        
        annotated_frame = frame.copy() 

        
        coco_detections = []
        coco_results = coco_model.predict(frame, device=0, conf=0.5, save=False, verbose=False)
        for box in coco_results[0].boxes:
            coco_detections.append({
                "box": list(map(int, box.xyxy[0])), "conf": float(box.conf[0]),
                "label": coco_model.names[int(box.cls[0])]
            })
        
        custom_detections = []
        custom_results = custom_model.predict(frame, device=0, conf=0.4, save=False, verbose=False)
        for box in custom_results[0].boxes:
            custom_detections.append({
                "box": list(map(int, box.xyxy[0])), "conf": float(box.conf[0]),
                "label": custom_model.names[int(box.cls[0])]
            })
            
       
        final_detections = []
        suppressed_coco_indices = set()

        for custom_det in custom_detections:
            best_iou, best_match_idx = 0, -1
            for i, coco_det in enumerate(coco_detections):
                iou = calculate_iou(custom_det["box"], coco_det["box"])
                if iou > best_iou:
                    best_iou, best_match_idx = iou, i

            if best_iou > IOU_THRESHOLD:
                coco_match = coco_detections[best_match_idx]
                if custom_det["conf"] >= coco_match["conf"]:
                    final_detections.append({"det": custom_det, "color": CUSTOM_COLOR})
                else:
                    final_detections.append({"det": coco_match, "color": COCO_COLOR})
                suppressed_coco_indices.add(best_match_idx)
            else:
                final_detections.append({"det": custom_det, "color": CUSTOM_COLOR})

        for i, coco_det in enumerate(coco_detections):
            if i not in suppressed_coco_indices:
                final_detections.append({"det": coco_det, "color": COCO_COLOR})

        
        for item in final_detections:
            det = item["det"]
            color = item["color"]
            x1, y1, x2, y2 = det["box"]
            label_text = f"{det['label']} {det['conf']:.2f}"
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, THICKNESS)
            cv2.putText(annotated_frame, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, THICKNESS)

        
        out.write(annotated_frame)
        cv2.imshow("Merged Detections (Live)", annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("\nProcessing finished.")
    print(f" Video saved successfully to {OUTPUT_VIDEO_PATH}")

if __name__ == "__main__":
    process_video(INPUT_VIDEO)