from ultralytics import YOLO
import cv2
import os
import numpy as np


coco_model = YOLO("yolov8s.pt") 
custom_model = YOLO("runs/detect/yolov8s_indian_vehicles_gpu123/weights/best.pt") 


INPUT_IMAGE = "Screenshot 2025-10-04 144540.png"
OUTPUT_DIR = "merged_predictions_iou"
os.makedirs(OUTPUT_DIR, exist_ok=True)


COCO_COLOR = (255, 0, 0)      
CUSTOM_COLOR = (0, 255, 0)    
THICKNESS = 2
FONT_SCALE = 0.7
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
    
    iou = inter_area / union_area if union_area > 0 else 0
    return iou

def predict_and_draw_on_image(image_path):
    """Runs predictions, de-duplicates based on IoU and confidence, then draws."""
    original_img = cv2.imread(image_path)
    if original_img is None:
        print(f"Error: Could not load image at {image_path}")
        return
    
    annotated_img = original_img.copy()

    
    coco_detections = []
    custom_detections = []

    print("Running prediction with COCO model...")
    coco_results = coco_model.predict(original_img, device=0, conf=0.5, save=False, verbose=False)
    for box in coco_results[0].boxes:
        coco_detections.append({
            "box": list(map(int, box.xyxy[0])),
            "conf": float(box.conf[0]),
            "label": coco_model.names[int(box.cls[0])]
        })
    
    print("Running prediction with Custom model...")
    custom_results = custom_model.predict(original_img, device=0, conf=0.4, save=False, verbose=False)
    for box in custom_results[0].boxes:
        custom_detections.append({
            "box": list(map(int, box.xyxy[0])),
            "conf": float(box.conf[0]),
            "label": custom_model.names[int(box.cls[0])]
        })
        
    
    final_detections = []
    
    suppressed_coco_indices = set()

    for custom_det in custom_detections:
        best_iou = 0
        best_match_idx = -1
        

        for i, coco_det in enumerate(coco_detections):
            iou = calculate_iou(custom_det["box"], coco_det["box"])
            if iou > best_iou:
                best_iou = iou
                best_match_idx = i

       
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

   
    print(f"\nDrawing {len(final_detections)} final detections after de-duplication.")
    for item in final_detections:
        det = item["det"]
        color = item["color"]
        x1, y1, x2, y2 = det["box"]
        label_text = f"{det['label']} {det['conf']:.2f}"
        
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, THICKNESS)
        cv2.putText(annotated_img, label_text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, color, THICKNESS)

    
    save_path = os.path.join(OUTPUT_DIR, os.path.basename(image_path))
    cv2.imwrite(save_path, annotated_img)
    print(f" Saved combined result to {save_path}")

    cv2.imshow("Merged Detections (Blue=COCO, Green=Custom)", annotated_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    predict_and_draw_on_image(INPUT_IMAGE)
    print("Prediction completed!")