import cv2
import mediapipe as mp
import numpy as np

# Inicializar MediaPipe
mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(max_num_hands=2,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.5)

face_mesh = mp_face.FaceMesh(static_image_mode=False,
                             max_num_faces=1,
                             min_detection_confidence=0.5,
                             min_tracking_confidence=0.5)

# Captura de cámara
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Procesamiento de manos
    hand_result = hands.process(rgb_frame)
    if hand_result.multi_hand_landmarks:
        for hand_landmarks in hand_result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            for i, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * width), int(lm.y * height)
                cv2.circle(frame, (cx, cy), 5, (0, 255, 0), -1)
                cv2.putText(frame, f'{i}', (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

    # Procesamiento de rostro
    face_result = face_mesh.process(rgb_frame)
    if face_result.multi_face_landmarks:
        for face_landmarks in face_result.multi_face_landmarks:
            mp_drawing.draw_landmarks(frame, face_landmarks, mp_face.FACEMESH_CONTOURS)

            # Coordenadas de la boca
            mouth_left = face_landmarks.landmark[61]
            mouth_right = face_landmarks.landmark[291]
            mouth_top = face_landmarks.landmark[13]
            mouth_bottom = face_landmarks.landmark[14]

            # Convertir a píxeles
            x1, y1 = int(mouth_left.x * width), int(mouth_left.y * height)
            x2, y2 = int(mouth_right.x * width), int(mouth_right.y * height)
            y_top = int(mouth_top.y * height)
            y_bottom = int(mouth_bottom.y * height)

            # Evaluar expresión (simple)
            mouth_height = y_bottom - y_top
            mouth_width = x2 - x1
            smile_ratio = mouth_height / mouth_width

            if smile_ratio > 0.10:
                emotion = "Feliz"
                color = (0,255,255)
            else:
                emotion = "Normal"
                color = (0, 255, 0)

            cv2.putText(frame, f"Estado emocional: {emotion}", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Redimensionar salida a 1920x1080
    frame_resized = cv2.resize(frame, (800, 800))

    # Mostrar resultado
    cv2.imshow("Mano y rostro", frame_resized)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()
