"""
Hand Drawing Alphabet Recognition System
Draw letters in the air with your finger, and the AI will predict them!
"""

import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import pickle
import os
import time
from collections import deque

class HandDrawingRecognizer:
    def __init__(self):
        # Initialize MediaPipe Hand Tracking
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        
        # Drawing parameters
        self.canvas = None
        self.points = []
        self.drawing = False
        self.last_point = None
        
        # Letter prediction
        self.letter_model = None
        self.letter_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 
                              'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
                              'U', 'V', 'W', 'X', 'Y', 'Z']
        
        # For smoothing
        self.point_history = deque(maxlen=5)
        
        # Colors
        self.colors = {
            'drawing': (0, 255, 0),      # Green
            'prediction': (255, 0, 0),    # Blue
            'text': (255, 255, 255),      # White
            'background': (0, 0, 0),       # Black
            'highlight': (0, 0, 255)       # Red
        }
        
    def create_model(self):
        """Create a neural network for letter recognition"""
        model = keras.Sequential([
            layers.Input(shape=(64, 64, 1)),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.MaxPooling2D((2, 2)),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.Flatten(),
            layers.Dense(128, activation='relu'),
            layers.Dropout(0.5),
            layers.Dense(64, activation='relu'),
            layers.Dense(26, activation='softmax')  # 26 letters
        ])
        
        model.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def generate_training_data(self, num_samples_per_letter=100):
        """Generate synthetic training data for letters"""
        print("Generating training data...")
        
        X_train = []
        y_train = []
        
        for letter_idx, letter in enumerate(self.letter_labels):
            print(f"Generating samples for letter: {letter}")
            
            for sample in range(num_samples_per_letter):
                # Create a blank canvas
                img = np.zeros((64, 64), dtype=np.uint8)
                
                if letter == 'A':
                    # Draw A
                    cv2.line(img, (20, 50), (32, 20), 255, 2)
                    cv2.line(img, (32, 20), (44, 50), 255, 2)
                    cv2.line(img, (26, 35), (38, 35), 255, 2)
                    
                elif letter == 'B':
                    # Draw B
                    cv2.line(img, (25, 20), (25, 50), 255, 2)
                    cv2.ellipse(img, (35, 30), (8, 8), 0, 0, 360, 255, 2)
                    cv2.ellipse(img, (35, 45), (8, 8), 0, 0, 360, 255, 2)
                    
                elif letter == 'C':
                    # Draw C
                    cv2.ellipse(img, (32, 35), (15, 20), 0, 30, 330, 255, 2)
                    
                elif letter == 'D':
                    # Draw D
                    cv2.line(img, (25, 20), (25, 50), 255, 2)
                    cv2.ellipse(img, (35, 35), (10, 18), 0, -30, 210, 255, 2)
                    
                elif letter == 'E':
                    # Draw E
                    cv2.line(img, (25, 20), (25, 50), 255, 2)
                    cv2.line(img, (25, 20), (45, 20), 255, 2)
                    cv2.line(img, (25, 35), (40, 35), 255, 2)
                    cv2.line(img, (25, 50), (45, 50), 255, 2)
                    
                elif letter == 'F':
                    # Draw F
                    cv2.line(img, (25, 20), (25, 50), 255, 2)
                    cv2.line(img, (25, 20), (45, 20), 255, 2)
                    cv2.line(img, (25, 35), (40, 35), 255, 2)
                    
                elif letter == 'G':
                    # Draw G
                    cv2.ellipse(img, (37, 35), (15, 20), 0, 30, 360, 255, 2)
                    cv2.line(img, (45, 35), (45, 45), 255, 2)
                    
                elif letter == 'H':
                    # Draw H
                    cv2.line(img, (20, 20), (20, 50), 255, 2)
                    cv2.line(img, (44, 20), (44, 50), 255, 2)
                    cv2.line(img, (20, 35), (44, 35), 255, 2)
                    
                elif letter == 'I':
                    # Draw I
                    cv2.line(img, (32, 20), (32, 50), 255, 2)
                    
                elif letter == 'J':
                    # Draw J
                    cv2.line(img, (40, 20), (40, 45), 255, 2)
                    cv2.ellipse(img, (32, 45), (8, 5), 0, 180, 360, 255, 2)
                    
                elif letter == 'K':
                    # Draw K
                    cv2.line(img, (25, 20), (25, 50), 255, 2)
                    cv2.line(img, (25, 35), (45, 20), 255, 2)
                    cv2.line(img, (25, 35), (45, 50), 255, 2)
                    
                elif letter == 'L':
                    # Draw L
                    cv2.line(img, (25, 20), (25, 50), 255, 2)
                    cv2.line(img, (25, 50), (45, 50), 255, 2)
                    
                elif letter == 'M':
                    # Draw M
                    cv2.line(img, (15, 50), (15, 20), 255, 2)
                    cv2.line(img, (15, 20), (32, 35), 255, 2)
                    cv2.line(img, (32, 35), (49, 20), 255, 2)
                    cv2.line(img, (49, 20), (49, 50), 255, 2)
                    
                elif letter == 'N':
                    # Draw N
                    cv2.line(img, (20, 50), (20, 20), 255, 2)
                    cv2.line(img, (20, 20), (44, 50), 255, 2)
                    cv2.line(img, (44, 50), (44, 20), 255, 2)
                    
                elif letter == 'O':
                    # Draw O
                    cv2.ellipse(img, (32, 35), (12, 18), 0, 0, 360, 255, 2)
                    
                elif letter == 'P':
                    # Draw P
                    cv2.line(img, (25, 20), (25, 50), 255, 2)
                    cv2.ellipse(img, (35, 30), (8, 8), 0, 0, 360, 255, 2)
                    
                elif letter == 'Q':
                    # Draw Q
                    cv2.ellipse(img, (32, 35), (12, 18), 0, 0, 360, 255, 2)
                    cv2.line(img, (40, 45), (50, 55), 255, 2)
                    
                elif letter == 'R':
                    # Draw R - This is the special one like your image!
                    cv2.line(img, (25, 20), (25, 50), 255, 2)
                    cv2.ellipse(img, (35, 30), (8, 8), 0, 0, 360, 255, 2)
                    cv2.line(img, (35, 35), (45, 50), 255, 2)
                    
                elif letter == 'S':
                    # Draw S
                    cv2.line(img, (40, 25), (30, 30), 255, 2)
                    cv2.line(img, (30, 30), (40, 40), 255, 2)
                    cv2.line(img, (40, 40), (30, 45), 255, 2)
                    
                elif letter == 'T':
                    # Draw T
                    cv2.line(img, (32, 20), (32, 50), 255, 2)
                    cv2.line(img, (20, 20), (44, 20), 255, 2)
                    
                elif letter == 'U':
                    # Draw U
                    cv2.line(img, (20, 20), (20, 40), 255, 2)
                    cv2.ellipse(img, (32, 40), (12, 5), 0, 180, 360, 255, 2)
                    cv2.line(img, (44, 20), (44, 40), 255, 2)
                    
                elif letter == 'V':
                    # Draw V
                    cv2.line(img, (20, 20), (32, 45), 255, 2)
                    cv2.line(img, (32, 45), (44, 20), 255, 2)
                    
                elif letter == 'W':
                    # Draw W
                    cv2.line(img, (15, 20), (22, 45), 255, 2)
                    cv2.line(img, (22, 45), (32, 25), 255, 2)
                    cv2.line(img, (32, 25), (42, 45), 255, 2)
                    cv2.line(img, (42, 45), (49, 20), 255, 2)
                    
                elif letter == 'X':
                    # Draw X
                    cv2.line(img, (20, 20), (44, 50), 255, 2)
                    cv2.line(img, (44, 20), (20, 50), 255, 2)
                    
                elif letter == 'Y':
                    # Draw Y
                    cv2.line(img, (20, 20), (32, 35), 255, 2)
                    cv2.line(img, (44, 20), (32, 35), 255, 2)
                    cv2.line(img, (32, 35), (32, 50), 255, 2)
                    
                elif letter == 'Z':
                    # Draw Z
                    cv2.line(img, (20, 20), (44, 20), 255, 2)
                    cv2.line(img, (44, 20), (20, 50), 255, 2)
                    cv2.line(img, (20, 50), (44, 50), 255, 2)
                
                # Add some variation
                noise = np.random.normal(0, 10, img.shape)
                img = cv2.add(img, noise.astype(np.uint8))
                
                # Apply random shifts
                M = np.float32([[1, 0, np.random.randint(-5, 5)], 
                               [0, 1, np.random.randint(-5, 5)]])
                img = cv2.warpAffine(img, M, (64, 64))
                
                X_train.append(img)
                y_train.append(letter_idx)
        
        X_train = np.array(X_train).reshape(-1, 64, 64, 1) / 255.0
        y_train = keras.utils.to_categorical(y_train, 26)
        
        return X_train, y_train
    
    def train_model(self, epochs=20):
        """Train the letter recognition model"""
        print("Creating model...")
        self.letter_model = self.create_model()
        
        print("Generating training data...")
        X_train, y_train = self.generate_training_data()
        
        print("Training model...")
        history = self.letter_model.fit(
            X_train, y_train,
            epochs=epochs,
            validation_split=0.2,
            batch_size=32,
            verbose=1
        )
        
        print("Model trained successfully!")
        return history
    
    def save_model(self, model_path='letter_model.h5'):
        """Save the trained model"""
        if self.letter_model:
            self.letter_model.save(model_path)
            print(f"Model saved to {model_path}")
    
    def load_model(self, model_path='letter_model.h5'):
        """Load a trained model"""
        if os.path.exists(model_path):
            self.letter_model = keras.models.load_model(model_path)
            print(f"Model loaded from {model_path}")
            return True
        return False
    
    def predict_letter(self, drawing):
        """Predict the letter from drawing"""
        if self.letter_model is None:
            return "?", 0.0
        
        # Preprocess the drawing
        if len(drawing.shape) == 2:
            drawing = drawing.reshape(64, 64, 1)
        drawing = drawing.astype(np.float32) / 255.0
        drawing = np.expand_dims(drawing, axis=0)
        
        # Predict
        predictions = self.letter_model.predict(drawing, verbose=0)[0]
        letter_idx = np.argmax(predictions)
        confidence = predictions[letter_idx]
        
        return self.letter_labels[letter_idx], confidence
    
    def process_frame(self, frame):
        """Process each frame for hand tracking and drawing"""
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # Initialize canvas if needed
        if self.canvas is None:
            self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        # Create a clean copy for display
        display_frame = frame.copy()
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # Get index finger tip position
                index_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                x = int(index_tip.x * w)
                y = int(index_tip.y * h)
                
                # Get middle finger tip to check if finger is extended
                middle_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
                middle_mcp = hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
                
                # Check if index finger is extended (pointing)
                index_extended = index_tip.y < hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_MCP].y
                
                # Drawing mode: index finger extended
                if index_extended:
                    # Add point to history for smoothing
                    self.point_history.append((x, y))
                    
                    # Calculate smoothed position
                    if len(self.point_history) > 0:
                        avg_x = int(sum(p[0] for p in self.point_history) / len(self.point_history))
                        avg_y = int(sum(p[1] for p in self.point_history) / len(self.point_history))
                        
                        # Draw on canvas
                        if self.last_point is not None:
                            cv2.line(self.canvas, self.last_point, (avg_x, avg_y), 
                                    self.colors['drawing'], 3)
                            cv2.line(display_frame, self.last_point, (avg_x, avg_y),
                                    self.colors['drawing'], 3)
                        
                        self.last_point = (avg_x, avg_y)
                        self.points.append((avg_x, avg_y))
                        
                        # Draw current finger position
                        cv2.circle(display_frame, (avg_x, avg_y), 8, (0, 255, 0), -1)
                else:
                    self.last_point = None
                    self.point_history.clear()
                
                # Draw all hand landmarks
                self.mp_draw.draw_landmarks(
                    display_frame, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2)
                )
        
        # Merge canvas with frame
        mask = self.canvas > 0
        display_frame[mask] = self.canvas[mask]
        
        return display_frame
    
    def clear_canvas(self):
        """Clear the drawing canvas"""
        self.canvas = None
        self.points = []
        self.last_point = None
        self.point_history.clear()
    
    def save_drawing(self, filename='drawing.png'):
        """Save the current drawing"""
        if self.canvas is not None:
            # Convert to grayscale and resize for prediction
            gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (64, 64))
            cv2.imwrite(filename, resized)
            print(f"Drawing saved to {filename}")
            return resized
        return None
    
    def run(self):
        """Main loop for hand drawing recognition"""
        # Try to load model, or train if not exists
        if not self.load_model():
            print("No existing model found. Training new model...")
            self.train_model(epochs=15)
            self.save_model()
        
        # Initialize webcam
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n" + "="*50)
        print("HAND DRAWING ALPHABET RECOGNITION")
        print("="*50)
        print("\nInstructions:")
        print("  ✨ Use your INDEX FINGER to draw in the air")
        print("  🧹 Press 'c' to clear the canvas")
        print("  🔮 Press 'p' to predict the letter")
        print("  💾 Press 's' to save the drawing")
        print("  🚪 Press 'q' to quit")
        print("\nTry drawing the letter 'R' like in your image!")
        print("="*50 + "\n")
        
        prediction_text = ""
        confidence_text = ""
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame for hand tracking and drawing
            display_frame = self.process_frame(frame)
            
            # Add instructions and info to frame
            cv2.putText(display_frame, "Draw with index finger", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.colors['text'], 2)
            cv2.putText(display_frame, "Press 'c' to clear", (10, 60),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 1)
            cv2.putText(display_frame, "Press 'p' to predict", (10, 90),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.colors['text'], 1)
            
            # Show prediction if available
            if prediction_text:
                color = self.colors['highlight'] if prediction_text == 'R' else self.colors['prediction']
                cv2.putText(display_frame, f"Prediction: {prediction_text}", 
                           (display_frame.shape[1] - 300, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
                cv2.putText(display_frame, f"Confidence: {confidence_text}", 
                           (display_frame.shape[1] - 300, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.colors['text'], 2)
            
            # Show frame
            cv2.imshow("Hand Drawing Alphabet Recognition", display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.clear_canvas()
                prediction_text = ""
                confidence_text = ""
                print("Canvas cleared!")
            elif key == ord('p'):
                if self.canvas is not None and np.any(self.canvas):
                    # Convert to grayscale and resize for prediction
                    gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
                    resized = cv2.resize(gray, (64, 64))
                    
                    # Predict
                    letter, confidence = self.predict_letter(resized)
                    prediction_text = letter
                    confidence_text = f"{confidence*100:.1f}%"
                    
                    print(f"\n🎨 Predicted Letter: {letter} (Confidence: {confidence*100:.1f}%)")
                    
                    # Special message for R
                    if letter == 'R':
                        print("   🤞 You drew an R! Just like in the Ironman image!")
                    elif confidence > 0.7:
                        print(f"   Good drawing!")
                    else:
                        print(f"   Try drawing more clearly")
                else:
                    print("❗ No drawing detected. Please draw something first!")
            elif key == ord('s'):
                self.save_drawing()
        
        cap.release()
        cv2.destroyAllWindows()

# Create a simpler version that just tracks finger for drawing
class SimpleFingerDrawer:
    """Simplified version just for drawing letters with finger"""
    
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.drawing = False
        self.canvas = None
        self.last_point = None
        
    def run(self):
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        print("\n" + "="*50)
        print("SIMPLE FINGER DRAWING - Draw the letter R!")
        print("="*50)
        print("\nInstructions:")
        print("  👆 Hold up your INDEX FINGER to draw")
        print("  ✊ Make a fist to stop drawing")
        print("  🧹 Press 'c' to clear")
        print("  🚪 Press 'q' to quit")
        print("\nTry drawing the letter 'R' like this:")
        print("  |‾")
        print("  |  )")
        print("  |_")
        print("="*50 + "\n")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            
            if self.canvas is None:
                self.canvas = np.zeros((h, w, 3), dtype=np.uint8)
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb_frame)
            
            display_frame = frame.copy()
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Get finger positions
                    index_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
                    index_pip = hand_landmarks.landmark[self.mp_hands.HandLandmark.INDEX_FINGER_PIP]
                    middle_tip = hand_landmarks.landmark[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
                    
                    x = int(index_tip.x * w)
                    y = int(index_tip.y * h)
                    
                    # Check if index finger is extended (pointing)
                    index_extended = index_tip.y < index_pip.y
                    
                    # Check if making fist (all fingers curled)
                    fist = index_tip.y > index_pip.y
                    
                    if index_extended and not fist:
                        # Drawing mode
                        if self.last_point is not None:
                            cv2.line(self.canvas, self.last_point, (x, y), (0, 255, 0), 5)
                            cv2.line(display_frame, self.last_point, (x, y), (0, 255, 0), 5)
                        
                        self.last_point = (x, y)
                        
                        # Draw finger tip
                        cv2.circle(display_frame, (x, y), 10, (0, 255, 0), -1)
                        cv2.putText(display_frame, "DRAWING", (x - 50, y - 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    else:
                        self.last_point = None
                        # Show fist detection
                        cv2.putText(display_frame, "FIST - NOT DRAWING", (50, 100),
                                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    
                    # Draw hand landmarks
                    self.mp_draw.draw_landmarks(
                        display_frame, 
                        hand_landmarks, 
                        self.mp_hands.HAND_CONNECTIONS
                    )
            
            # Merge canvas with frame
            mask = self.canvas > 0
            display_frame[mask] = self.canvas[mask]
            
            # Add instructions
            cv2.putText(display_frame, "Index Finger: Draw | Fist: Stop | 'c': Clear | 'q': Quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Show R letter guide
            cv2.putText(display_frame, "Try drawing R:", 
                       (display_frame.shape[1] - 250, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
            
            cv2.imshow("Draw R with Your Finger", display_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                self.canvas = None
                self.last_point = None
                print("Canvas cleared!")
        
        cap.release()
        cv2.destroyAllWindows()

# Main execution
if __name__ == "__main__":
    print("Choose mode:")
    print("1. Full Recognition (with AI prediction)")
    print("2. Simple Drawing (just draw)")
    
    choice = input("Enter 1 or 2: ").strip()
    
    if choice == "1":
        # Full version with AI prediction
        recognizer = HandDrawingRecognizer()
        recognizer.run()
    else:
        # Simple version just for drawing
        drawer = SimpleFingerDrawer()
        drawer.run()