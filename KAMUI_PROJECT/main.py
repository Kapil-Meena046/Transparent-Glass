
import cv2
import mediapipe as mp
import numpy as np

# =====================================
# 1. INITIALIZE MEDIAPIPE
# =====================================

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_selfie = mp.solutions.selfie_segmentation
mp_draw = mp.solutions.drawing_utils

# Hand tracking
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Face tracking
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Human segmentation
selfie_segmentation = mp_selfie.SelfieSegmentation(
    model_selection=1
)

# =====================================
# 2. CAMERA
# =====================================

camera = cv2.VideoCapture(0, cv2.CAP_AVFOUNDATION)

if not camera.isOpened():
    print("ERROR: Camera not detected!")
    exit()

print("KAMUI: BODY SEGMENTATION ONLINE")


# =====================================
# 3. V SIGN DETECTION
# =====================================

def detect_v_sign(hand):

    landmarks = hand.landmark

    index_up = landmarks[8].y < landmarks[6].y
    middle_up = landmarks[12].y < landmarks[10].y

    ring_down = landmarks[16].y > landmarks[14].y
    pinky_down = landmarks[20].y > landmarks[18].y

    return (
        index_up
        and middle_up
        and ring_down
        and pinky_down
    )


# =====================================
# 4. MAIN VIDEO LOOP
# =====================================

while camera.isOpened():

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process hand
    hand_results = hands.process(rgb)

    # Process face
    face_results = face_mesh.process(rgb)

    # Process body segmentation
    segmentation_results = selfie_segmentation.process(rgb)

    # Default status
    status = "WAITING FOR V SIGN"
    color = (255, 255, 255)

    # =================================
    # 5. HAND DETECTION
    # =================================

    if hand_results.multi_hand_landmarks:

        for hand in hand_results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            if detect_v_sign(hand):

                status = "KAMUI ACTIVATED"
                color = (0, 255, 0)

    # =================================
    # 6. FACE AND EYE TRACKING
    # =================================

    if face_results.multi_face_landmarks:

        for face in face_results.multi_face_landmarks:

            left_eye = face.landmark[468]

            kamui_x = int(left_eye.x * w)
            kamui_y = int(left_eye.y * h)

            cv2.circle(
                frame,
                (kamui_x, kamui_y),
                9,
                (0, 0, 255),
                -1
            )

            cv2.putText(
                frame,
                "KAMUI CENTER",
                (kamui_x + 12, kamui_y - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                "FACE DETECTED",
                (30, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )

    # =================================
    # 7. BODY SEGMENTATION
    # =================================

    mask = segmentation_results.segmentation_mask

    # Convert confidence mask into binary mask
    binary_mask = mask > 0.5

    # Create green overlay
    green_overlay = np.zeros_like(frame)

    green_overlay[:] = (0, 255, 0)

    # Blend original image with green overlay
    highlighted_frame = cv2.addWeighted(
        frame,
        0.65,
        green_overlay,
        0.35,
        0
    )

    # Apply green overlay ONLY to detected person
    output = np.where(
        binary_mask[:, :, np.newaxis],
        highlighted_frame,
        frame
    )

    # =================================
    # 8. DISPLAY STATUS
    # =================================

    cv2.putText(
        output,
        status,
        (30, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2
    )

    # Show segmented output
    cv2.imshow(
        "KAMUI - Body Segmentation",
        output
    )

    # Show original binary body mask
    mask_display = (binary_mask * 255).astype(np.uint8)

    cv2.imshow(
        "KAMUI - Body Mask",
        mask_display
    )

    # ESC to exit
    if cv2.waitKey(1) & 0xFF == 27:
        break


# =====================================
# 9. CLEANUP
# =====================================

camera.release()

hands.close()
face_mesh.close()
selfie_segmentation.close()

cv2.destroyAllWindows()

print("KAMUI: SYSTEM OFFLINE")
