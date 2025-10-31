import cv2
import mediapipe as mp
import pyautogui
import numpy as np

# Initialize webcam and FaceMesh
cam = cv2.VideoCapture(0)
face_mesh = mp.solutions.face_mesh.FaceMesh(refine_landmarks=True)
screen_w, screen_h = pyautogui.size()

# Function to calculate EAR (Eye Aspect Ratio)
def calculate_ear(eye_landmarks):
    # EAR formula: (|p2 - p6| + |p3 - p5|) / (2 * |p1 - p4|)
    vertical1 = np.linalg.norm(np.array([eye_landmarks[1].x, eye_landmarks[1].y]) - np.array([eye_landmarks[5].x, eye_landmarks[5].y]))
    vertical2 = np.linalg.norm(np.array([eye_landmarks[2].x, eye_landmarks[2].y]) - np.array([eye_landmarks[4].x, eye_landmarks[4].y]))
    horizontal = np.linalg.norm(np.array([eye_landmarks[0].x, eye_landmarks[0].y]) - np.array([eye_landmarks[3].x, eye_landmarks[3].y]))
    ear = (vertical1 + vertical2) / (2.0 * horizontal)
    return ear

# EAR threshold for blink detection
EAR_THRESHOLD = 0.2  # Adjust this as needed
BLINK_FRAMES = 3  # Number of frames to register a "click" on blink
blink_counter = 0  # Count frames where EAR < threshold

while True:
    _, frame = cam.read()
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    output = face_mesh.process(rgb_frame)
    landmark_points = output.multi_face_landmarks
    frame_h, frame_w, _ = frame.shape
    
    if landmark_points:
        landmarks = landmark_points[0].landmark
        
        # Eye tracking (left eye)
        left_eye_indices = [33, 160, 158, 133, 153, 144]  # Landmarks for left eye
        left_eye_landmarks = [landmarks[i] for i in left_eye_indices]

        # Calculate EAR for blink detection
        ear = calculate_ear(left_eye_landmarks)
        
        # Detect blink
        if ear < EAR_THRESHOLD:
            blink_counter += 1
            if blink_counter == BLINK_FRAMES:
                pyautogui.click()  # Register a single click
                blink_counter = 0  # Reset after click
        else:
            blink_counter = 0  # Reset if no blink is detected
        
        # Display eye landmarks
        for landmark in left_eye_landmarks:
            x = int(landmark.x * frame_w)
            y = int(landmark.y * frame_h)
            cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            
        # Map eye movement to screen position (optional)
        eye_center = landmarks[474]  # Use a center landmark for smoother control
        screen_x = screen_w / frame_w * int(eye_center.x * frame_w)
        screen_y = screen_h / frame_h * int(eye_center.y * frame_h)
        pyautogui.moveTo(screen_x, screen_y)
    
    # Display frame and add an exit option
    cv2.imshow('Eye-Controlled Mouse', frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key to exit
        break

cam.release()
cv2.destroyAllWindows()
 