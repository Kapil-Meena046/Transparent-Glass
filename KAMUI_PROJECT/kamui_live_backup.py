
import cv2
import mediapipe as mp
import numpy as np
import time

# ==========================================
# KAMUI LIVE SYSTEM
# ==========================================

WIDTH = 900
HEIGHT = 700

ABSORPTION_DURATION = 1.5
COOLDOWN = 2.0
RIBBON_COUNT = 6

# ==========================================
# MEDIAPIPE INITIALIZATION
# ==========================================

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_selfie = mp.solutions.selfie_segmentation
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

segmenter = mp_selfie.SelfieSegmentation(
    model_selection=1
)

# ==========================================
# CAMERA
# ==========================================

camera = cv2.VideoCapture(
    0,
    cv2.CAP_AVFOUNDATION
)

if not camera.isOpened():
    raise RuntimeError("KAMUI ERROR: CAMERA NOT FOUND")

print("KAMUI SYSTEM ONLINE")
print("SHOW V SIGN TO ACTIVATE")
print("PRESS ESC TO EXIT")

# ==========================================
# GESTURE DETECTION
# ==========================================

def detect_v_sign(hand):

    lm = hand.landmark

    index_up = lm[8].y < lm[6].y
    middle_up = lm[12].y < lm[10].y

    ring_down = lm[16].y > lm[14].y
    pinky_down = lm[20].y > lm[18].y

    return (
        index_up
        and middle_up
        and ring_down
        and pinky_down
    )


# ==========================================
# KAMUI STATE
# ==========================================

active = False
start_time = 0
last_activation = 0

eye_position = None

# ==========================================
# MAIN LOOP
# ==========================================

while camera.isOpened():

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # Process tracking
    hand_results = hands.process(rgb)
    face_results = face_mesh.process(rgb)
    segmentation = segmenter.process(rgb)

    now = time.monotonic()

    # ======================================
    # 1. HAND GESTURE
    # ======================================

    v_detected = False

    if hand_results.multi_hand_landmarks:

        for hand in hand_results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand,
                mp_hands.HAND_CONNECTIONS
            )

            if detect_v_sign(hand):
                v_detected = True

    # ======================================
    # 2. EYE TRACKING
    # ======================================

    if face_results.multi_face_landmarks:

        face = face_results.multi_face_landmarks[0]

        # First refined iris center
        iris = face.landmark[468]

        current_eye = (
            int(iris.x * w),
            int(iris.y * h)
        )

        if eye_position is None:
            eye_position = current_eye
        else:
            eye_position = (
                int(0.7 * eye_position[0] + 0.3 * current_eye[0]),
                int(0.7 * eye_position[1] + 0.3 * current_eye[1])
            )

    # ======================================
    # 3. SEGMENTATION
    # ======================================

    person_mask = (
        segmentation.segmentation_mask > 0.55
    )

    # ======================================
    # 4. ACTIVATE KAMUI
    # ======================================

    if (
        v_detected
        and not active
        and eye_position is not None
        and now - last_activation > COOLDOWN
    ):

        active = True
        start_time = now
        last_activation = now

        print("KAMUI ACTIVATED!")

    output = frame.copy()

    # ======================================
    # 5. KAMUI ABSORPTION
    # ======================================

    if active and eye_position is not None:

        elapsed = now - start_time

        progress = min(
            elapsed / ABSORPTION_DURATION,
            1.0
        )

        ex, ey = eye_position

        yy, xx = np.indices((h, w))

        dx = xx.astype(np.float32) - ex
        dy = yy.astype(np.float32) - ey

        radius = np.sqrt(dx**2 + dy**2)

        angle = np.arctan2(dy, dx)

        # Find the person's maximum distance
        ys, xs = np.where(person_mask)

        if len(xs) > 0:

            max_radius = np.max(
                np.sqrt(
                    (xs - ex)**2 +
                    (ys - ey)**2
                )
            )

        else:
            max_radius = 300

        max_radius = max(max_radius, 50)

        # ----------------------------------
        # SPIRAL RIBBONS
        # ----------------------------------

        phase = (
            RIBBON_COUNT * angle
            - radius * 0.022
            + elapsed * 12.0
            + 0.18 * np.sin(angle * 3 + elapsed * 5)
        )

        # Ribbons start thin and widen
        ribbon_width = (
            0.035
            + 0.13 * (radius / max_radius)
            + 0.12 * progress
        )

        spiral_mask = (
            np.abs(np.sin(phase)) < ribbon_width
        )

        spiral_mask &= person_mask

        # ----------------------------------
        # BODY ABSORPTION
        # ----------------------------------

        # The visible body shrinks toward the eye
        remaining_radius = (
            max_radius * (1.0 - progress) ** 0.85
        )

        remaining_person = (
            person_mask & (radius < remaining_radius)
        )

        # Black spiral ribbons consume body
        output[spiral_mask] = (0, 0, 0)

        # Remove body progressively
        disappearing = person_mask & ~remaining_person

        output[disappearing] = (0, 0, 0)

        # ----------------------------------
        # VORTEX CENTER
        # ----------------------------------

        cv2.circle(
            output,
            eye_position,
            int(8 + progress * 18),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            output,
            "KAMUI",
            (ex + 20, ey - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        # ----------------------------------
        # FINISH ABSORPTION
        # ----------------------------------

        if progress >= 1.0:

            active = False

            print("KAMUI: ABSORPTION COMPLETE")

    # ======================================
    # 6. NORMAL CAMERA DISPLAY
    # ======================================

    else:

        if eye_position is not None:

            cv2.circle(
                output,
                eye_position,
                6,
                (0, 0, 255),
                -1
            )

        status = (
            "KAMUI READY - SHOW V SIGN"
            if eye_position is not None
            else "SEARCHING FOR FACE"
        )

        cv2.putText(
            output,
            status,
            (25, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # ======================================
    # 7. DISPLAY
    # ======================================

    cv2.imshow(
        "KAMUI - LIVE ABSORPTION SYSTEM",
        output
    )

    if cv2.waitKey(1) & 0xFF == 27:
        break


# ==========================================
# CLEANUP
# ==========================================

camera.release()

hands.close()
face_mesh.close()
segmenter.close()

cv2.destroyAllWindows()

print("KAMUI SYSTEM OFFLINE")
