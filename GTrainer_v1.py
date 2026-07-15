#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
TRAINING MODE ONLY - Separate script for collecting images and training model
Run this BEFORE mounting the camera on the conveyor
Usage: python3 train_only.py

AUTO-CAPTURE MODE: Press number key (1-4) to select category AND capture instantly
"""

import cv2
import numpy as np
import os
import time
import subprocess
import tempfile
import joblib
import traceback
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler

# ----------------------------
# CONFIGURATION
# ----------------------------
# Categories (NO "other" - only 4 main categories)
CATEGORIES = ['plastic_bottle', 'plastic', 'can', 'paper']

DATASET_DIR = "trash_dataset"
MODEL_PATH = "trash_model_enhanced.pkl"

# Camera settings
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480

# Auto-capture delay (seconds) - gives you time to position item
AUTO_CAPTURE_DELAY = 0.5  # 0.5 second delay before capturing

# ----------------------------
# FEATURE EXTRACTION (80-dim - matches main code)
# ----------------------------
def extract_features(image):
    """80-dim feature extraction - IDENTICAL to main code"""
    image = cv2.resize(image, (224, 224))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = []
    for channel in range(3):
        channel_data = image[:, :, channel]
        features.extend([
            np.mean(channel_data), np.std(channel_data),
            np.median(channel_data), np.min(channel_data), np.max(channel_data)
        ])

    h_mean, h_std = np.mean(hsv[:, :, 0]), np.std(hsv[:, :, 0])
    s_mean, s_std = np.mean(hsv[:, :, 1]), np.std(hsv[:, :, 1])
    v_mean, v_std = np.mean(hsv[:, :, 2]), np.std(hsv[:, :, 2])
    features.extend([h_mean, h_std, s_mean, s_std, v_mean, v_std])

    l_mean, l_std = np.mean(lab[:, :, 0]), np.std(lab[:, :, 0])
    a_mean, a_std = np.mean(lab[:, :, 1]), np.std(lab[:, :, 1])
    b_mean, b_std = np.mean(lab[:, :, 2]), np.std(lab[:, :, 2])
    features.extend([l_mean, l_std, a_mean, a_std, b_mean, b_std])

    edges = cv2.Canny(gray, 50, 150)
    features.append(np.sum(edges > 0) / edges.size)

    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    gradient_magnitude = np.sqrt(sobelx ** 2 + sobely ** 2)
    features.extend([np.mean(gradient_magnitude), np.std(gradient_magnitude)])

    for i in range(3):
        hist = cv2.calcHist([image], [i], None, [16], [0, 256])
        hist = cv2.normalize(hist, hist).flatten()
        features.extend(hist.tolist())

    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        features.extend([cv2.contourArea(largest), cv2.arcLength(largest, True)])
    else:
        features.extend([0, 0])

    if len(features) != 80:
        if len(features) < 80:
            features.extend([0] * (80 - len(features)))
        else:
            features = features[:80]

    return np.array(features, dtype=float)

# ----------------------------
# CAMERA CLASS (using rpicam-still)
# ----------------------------
class TrainingCamera:
    def __init__(self, resolution=(640, 480)):
        self.resolution = resolution
        self.temp_dir = tempfile.mkdtemp()
        self.frame_count = 0

    def capture_frame(self):
        try:
            filename = os.path.join(self.temp_dir, f"frame_{self.frame_count}.jpg")
            self.frame_count += 1

            cmd = [
                'rpicam-still',
                '--width', str(self.resolution[0]),
                '--height', str(self.resolution[1]),
                '--output', filename,
                '--nopreview',
                '--timeout', '1',
                '--immediate'
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode == 0 and os.path.exists(filename):
                frame = cv2.imread(filename)
                try:
                    os.remove(filename)
                except:
                    pass
                return True, frame
            return False, None
        except Exception as e:
            print(f"Capture error: {e}")
            return False, None

    def cleanup(self):
        try:
            for file in os.listdir(self.temp_dir):
                os.remove(os.path.join(self.temp_dir, file))
            os.rmdir(self.temp_dir)
        except:
            pass

# ----------------------------
# AUTO-CAPTURE TRAINING MODE
# ----------------------------
def train_mode():
    print("\n" + "="*60)
    print("📸 AUTO-CAPTURE TRAINING MODE")
    print("   Categories: plastic_bottle, plastic, can, paper")
    print("   NO 'other' category")
    print("="*60)
    
    # Create dataset folders
    for category in CATEGORIES:
        os.makedirs(os.path.join(DATASET_DIR, category), exist_ok=True)
    
    # Initialize camera
    camera = TrainingCamera()
    current_category = CATEGORIES[0]
    captured_count = {cat: 0 for cat in CATEGORIES}
    
    print("\n📁 AUTO-CAPTURE MODE:")
    print("   🔹 Press '1-4' to select category AND capture instantly")
    print("   🔹 Press 'c' to capture with current category (manual)")
    print("   🔹 Press 't' to train model and exit")
    print("   🔹 Press 'q' to quit without training")
    print("   💡 Take 20-30 photos of EACH category from different angles")
    print("   💡 Place item in frame, press number key, it auto-captures!")
    print("\n" + "="*60 + "\n")
    
    # Show current category
    print(f"📁 Current category: {current_category.upper()}")
    print(f"   Press a number key (1-4) to capture as that category\n")
    
    try:
        while True:
            ret, frame = camera.capture_frame()
            if not ret or frame is None:
                time.sleep(0.05)
                continue
            
            h, w = frame.shape[:2]
            
            # Draw guide box
            cv2.rectangle(frame, (50, 50), (w-50, h-50), (0, 255, 0), 3)
            
            # Display info
            cv2.putText(frame, "AUTO-CAPTURE MODE", (w-220, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, f"CATEGORY: {current_category.replace('_', ' ').upper()}", (10, 40),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, f"Captured: {captured_count[current_category]}", (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show all category counts with quick capture hints
            y = 100
            for i, cat in enumerate(CATEGORIES, 1):
                color = (0, 255, 0) if cat == current_category else (150, 150, 150)
                display = cat.replace('_', ' ').upper()
                key_hint = f"[{i}]"
                cv2.putText(frame, f"{key_hint} {display}: {captured_count[cat]}", (10, y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                y += 20
            
            cv2.putText(frame, "1-4:Auto-Capture | C:Manual | T:Train | Q:Quit", (10, h-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            cv2.imshow("Auto-Capture Training", frame)
            
            key = cv2.waitKey(100) & 0xFF
            
            if key == ord('q'):
                print("\n👋 Quitting without training...")
                return False
            elif key == ord('t'):
                total = sum(captured_count.values())
                if total < 10:
                    print(f"\n⚠️ Only {total} images collected. Need at least 10 total.")
                    print("   Continue collecting or press 'q' to quit")
                    continue
                print(f"\n📸 Collected {total} images. Training model...")
                return True
            elif key == ord('c'):
                # Manual capture (with current category)
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                filename = f"{current_category}_{timestamp}.jpg"
                filepath = os.path.join(DATASET_DIR, current_category, filename)
                cv2.imwrite(filepath, frame)
                captured_count[current_category] += 1
                print(f"✅ Manual capture: {current_category} #{captured_count[current_category]}")
            elif ord('1') <= key <= ord('4'):
                # Auto-capture: switch category AND capture instantly
                idx = key - ord('1')
                if idx < len(CATEGORIES):
                    new_category = CATEGORIES[idx]
                    
                    # Auto-capture with new category
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    filename = f"{new_category}_{timestamp}.jpg"
                    filepath = os.path.join(DATASET_DIR, new_category, filename)
                    cv2.imwrite(filepath, frame)
                    captured_count[new_category] += 1
                    
                    # Update current category
                    current_category = new_category
                    
                    print(f"✅ Auto-captured: {current_category} #{captured_count[current_category]}")
    
    except KeyboardInterrupt:
        print("\n⚠️ Interrupted")
        return False
    finally:
        camera.cleanup()
        cv2.destroyAllWindows()
    
    return False

# ----------------------------
# TRAIN MODEL
# ----------------------------
def train_model():
    print("\n" + "="*60)
    print("🧠 Training Model...")
    print("="*60)
    
    X = []
    y = []
    
    for category in CATEGORIES:
        category_path = os.path.join(DATASET_DIR, category)
        if not os.path.exists(category_path):
            print(f"   ⚠️ No images for {category}")
            continue
            
        images = [f for f in os.listdir(category_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"   Loading {category}: {len(images)} images")
        
        for img_file in images:
            img_path = os.path.join(category_path, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                features = extract_features(img)
                X.append(features)
                y.append(category)
    
    if len(X) < 10:
        print(f"❌ Only {len(X)} images. Need at least 10 total.")
        return False
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\n✅ Loaded {len(X)} total images")
    
    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train_scaled, y_train)
    
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n📈 Training Accuracy: {accuracy:.3f}")
    print("\n   Classification Report:")
    print(classification_report(y_test, y_pred))
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test_scaled)
        avg_conf = np.mean(np.max(probs, axis=1))
    else:
        avg_conf = accuracy
    
    # Save model in the format your main code expects
    bundle = {
        'model': model,
        'scaler': scaler,
        'labels': CATEGORIES,
        'accuracy': accuracy,
        'avg_confidence': avg_conf
    }
    joblib.dump(bundle, MODEL_PATH)
    
    print(f"\n✅ Model saved to: {MODEL_PATH}")
    print(f"   Accuracy: {accuracy:.3f}")
    print(f"   Categories: {CATEGORIES}")
    return True

# ----------------------------
# MAIN
# ----------------------------
def main():
    print("="*60)
    print("📸 AUTO-CAPTURE TRAINING MODE")
    print("   Collect images and train model for conveyor sorter")
    print("="*60)
    print("\n💡 AUTO-CAPTURE: Press a number key (1-4) to capture instantly!")
    print("   No need to press 'c' - just press the category number")
    print("   Take 20-30 photos of each category from different angles")
    print("   After training, the model will be saved as:", MODEL_PATH)
    
    # Check if camera works
    print("\n🔍 Testing camera...")
    test_cam = TrainingCamera()
    ret, frame = test_cam.capture_frame()
    test_cam.cleanup()
    
    if not ret or frame is None:
        print("❌ Camera not working! Check:")
        print("   1. Camera is connected")
        print("   2. Run: sudo raspi-config → Interface Options → Camera → Enable")
        print("   3. Reboot: sudo reboot")
        return
    
    print("✅ Camera working!\n")
    
    # Run training mode
    should_train = train_mode()
    
    if should_train:
        success = train_model()
        if success:
            print("\n" + "="*60)
            print("🎉 TRAINING COMPLETE!")
            print("="*60)
            print(f"\n✅ Model saved to: {MODEL_PATH}")
            print("\n📦 Now mount the camera on the conveyor and run:")
            print("   python3 Final_GS_4.py")
        else:
            print("\n❌ Training failed. Please collect more images.")
    else:
        print("\n👋 Exited without training.")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Interrupted by user")
        cv2.destroyAllWindows()
    except Exception as e:
        print(f"\n❌ Error: {e}")
        traceback.print_exc()
        cv2.destroyAllWindows()