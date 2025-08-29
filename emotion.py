import cv2
import mediapipe as mp
import numpy as np

# Mediapipe face mesh
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

# Webcam
cap = cv2.VideoCapture(0)

# Expression classifier (simple heuristic)
def classify_expression(landmarks, img_w, img_h):
    # Get mouth landmarks
    top_lip = landmarks[13]  # upper lip
    bottom_lip = landmarks[14]  # lower lip

    left_eye = landmarks[159]  # upper eyelid
    right_eye = landmarks[145]  # lower eyelid

    # Convert to pixel coords
    top_lip_y = int(top_lip.y * img_h)
    bottom_lip_y = int(bottom_lip.y * img_h)
    mouth_gap = bottom_lip_y - top_lip_y

    eye_gap = int((right_eye.y - left_eye.y) * img_h)

    # Heuristic rules
    if mouth_gap > 25:
        return "Surprised 😲"
    elif mouth_gap > 15:
        return "Happy 😀"
    elif eye_gap < -2:
        return "Sad 😔"
    else:
        return "Neutral 😐"

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as face_mesh:

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_h, img_w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)

        expression = "No Face"
        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                # Draw mesh
                mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_TESSELATION,
                    mp_drawing.DrawingSpec(color=(0,255,0), thickness=1, circle_radius=1),
                    mp_drawing.DrawingSpec(color=(0,0,255), thickness=1)
                )

                # Get expression
                expression = classify_expression(face_landmarks.landmark, img_w, img_h)

        # Show result
        cv2.putText(frame, f"Expression: {expression}", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Facial Expression Detection", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
            break

cap.release()
cv2.destroyAllWindows()
