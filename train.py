from ultralytics import YOLO

def main():
   
    model = YOLO('yolov8s.pt')

   
    print("Starting model training on GPU...")
    results = model.train(
        data='merged_vehicle_dataset\data.yaml', 
        epochs=50,
        imgsz=640, 
        batch=16,
        name='yolov8s_indian_vehicles_gpu123',
        device=0


        
    )

    print("Training finished.")
    print(f"Model saved to: {results.save_dir}")

if __name__ == '__main__':
    main()