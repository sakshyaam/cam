import cv2
import mediapipe as mp
import time
import math

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(max_num_faces=1, min_detection_confidence=0.5, min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)

BLINK_START = None
blink_count = 0
blink_sequence = []

eye_closed = False

# Updated landmarks for more reliable EAR
LEFT_EYE = [159, 145, 153, 154, 155, 133]
RIGHT_EYE = [386, 374, 380, 381, 382, 263]

def calculate_EAR(landmarks, eye_points, w, h):
    coords = [(int(landmarks[p].x * w), int(landmarks[p].y * h)) for p in eye_points]
    # Vertical distances
    A = math.dist(coords[1], coords[4])
    B = math.dist(coords[2], coords[3])
    # Horizontal distance
    C = math.dist(coords[0], coords[5])
    EAR = (A + B) / (2.0 * C)
    return EAR

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    h, w, _ = frame.shape
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(image_rgb)

    if results.multi_face_landmarks:
        landmarks = results.multi_face_landmarks[0].landmark

        left_EAR = calculate_EAR(landmarks, LEFT_EYE, w, h)
        right_EAR = calculate_EAR(landmarks, RIGHT_EYE, w, h)
        avg_EAR = (left_EAR + right_EAR) / 2.0

        # Print EAR to tune threshold
        cv2.putText(frame, f"EAR: {avg_EAR:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        # Blink detection
        EAR_THRESHOLD = 0.25  # try 0.25–0.28 if needed
        if avg_EAR < EAR_THRESHOLD:
            if not eye_closed:
                eye_closed = True
                BLINK_START = time.time()
        else:
            if eye_closed:
                eye_closed = False
                duration = time.time() - BLINK_START
                BLINK_START = None
                blink_count += 1
                if duration < 0.3:
                    blink_sequence.append('.')
                else:
                    blink_sequence.append('-')
                print(f"Blink #{blink_count}: {blink_sequence}")

    cv2.putText(frame, f"Blink Count: {blink_count}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
    cv2.imshow("Blink to Morse Test", frame)

    if cv2.waitKey(5) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
