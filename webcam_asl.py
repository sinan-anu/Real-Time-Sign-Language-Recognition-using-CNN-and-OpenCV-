import cv2
import numpy as np
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import os
import sys

# Define the classes in the order expected by the model
# This corresponds to sorted(os.listdir(train_dir)) assuming standard ASL Dataset
CLASSES = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 
           'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 
           'del', 'nothing', 'space']

# Update this path if you saved the model with a different name or location
MODEL_PATH = r'C:\Users\Sinan\Desktop\Projects\Hand_guisters\model\signconvertor.keras'

def main():
    global MODEL_PATH
    # 1. Load the Model
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at: {MODEL_PATH}")
        print("Please open 'preprocessing_data.ipynb', run all cells to train the model, and ensure the model is saved.")
        print("You can save the model by running this in the notebook:")
        print("   model.save('signconvertor.keras')")
        
        # Check if the user wants to proceed with a dummy model or exit
        print("\nChecking if we can find the project directory...")
        # Fallback to check if the file is in the current directory
        if os.path.exists('signconvertor.keras'):
            MODEL_PATH = 'signconvertor.keras'
            print(f"Found model in current directory: {MODEL_PATH}")
        else:
            input("Press Enter to exit...")
            return

    print("Loading model...")
    try:
        model = load_model(MODEL_PATH)
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        input("Press Enter to exit...")
        return

    # 2. Setup Webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Starting webcam... Press 'q' to quit.")
    print("Put your hand inside the green box.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame")
            break
        
        # Flip frame horizontally for a mirror effect (more natural for user)
        frame = cv2.flip(frame, 1)
        
        # Define Region of Interest (ROI) box
        # Coordinates: (x1, y1) top-left, (x2, y2) bottom-right
        # Adjust these values to position the box where comfortable
        x1, y1 = 350, 100
        x2, y2 = 600, 350
        
        # Draw the ROI box on the frame (Green)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        # Extract the ROI from the frame
        roi = frame[y1:y2, x1:x2]
        
        if roi.size > 0:
            try:
                # Preprocessing steps (MUST match training data)
                # 1. Resize visual ROI to model input size (32x32)
                img = cv2.resize(roi, (32, 32))
                
                # 2. Convert BGR to RGB (Model trained on RGB)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # 3. Normalize pixel values to 0-1
                img = img.astype('float32') / 255.0
                
                # 4. Reshape to batch format (1, 32, 32, 3)
                img = np.expand_dims(img, axis=0)
                
                # Predict
                prediction = model.predict(img, verbose=0)
                class_idx = np.argmax(prediction)
                label = CLASSES[class_idx]
                confidence = prediction[0][class_idx]
                
                # Display the prediction on the screen
                text = f"{label} ({confidence*100:.1f}%)"
                
                # Color code confidence: Red < 50%, Yellow < 80%, Green > 80%
                color = (0, 255, 0)
                if confidence < 0.5:
                    color = (0, 0, 255)
                elif confidence < 0.8:
                    color = (0, 255, 255)
                    
                cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
            except Exception as e:
                print(f"Prediction error: {e}")

        # Show the frame
        cv2.imshow("ASL Detection - Press 'q' to quit", frame)
        
        # Exit on 'q' key
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
