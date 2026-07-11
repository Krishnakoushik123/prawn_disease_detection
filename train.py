# train.py
from ultralytics import YOLO
import sys

def main():
    # Force Python to print lines to the screen instantly instead of buffering them
    sys.stdout.reconfigure(line_buffering=True)
    
    print("--------------------------------------------------")
    print("Initializing Aquaculture Disease Trainer...")
    print("--------------------------------------------------")
    
    # 1. Load the lightweight YOLOv8 Nano model scaffolding
    model = YOLO('yolov8n.pt') 

    # 2. Start the training process safely
    print("Starting training phase... (This may take a moment to boot up)")
    
    model.train(
        # Use the absolute path to your configuration file to prevent file path errors
        data=r"C:\Users\krishna kaushik\OneDrive\Desktop\disease_detection\Shrimp Disease Detection.v1i.yolov8\data.yaml",   
        epochs=50,             # Number of training loops
        imgsz=640,             # Size to resize images to
        batch=8,               # Dropped to 8 to prevent Out Of Memory crashes on standard computers
        
        # FIX 1: Set to 'cpu' to ensure universal compatibility without crashing
        device='cpu',          
        
        # FIX 2: Set to 0 to stop multi-threading worker crashes on Windows
        workers=0,             
        
        verbose=True           # Force explicit terminal printouts
    )
    
    print("\n==================================================")
    print("Training complete! Your model is saved in runs/detect/train/weights/best.pt")
    print("==================================================")

if __name__ == '__main__':
    main()