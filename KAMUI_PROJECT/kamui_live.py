
import cv2
import mediapipe as mp
import numpy as np
import time
import math

# ---------------- CONFIGURATION ----------------

CAMERA_INDEX = 0
ABSORB_DURATION = 1.35
COOLDOWN = 1.0
WHITE_BACKGROUND = (255, 255, 255)

mp_hands = mp.solutions.hands
mp_face = mp.solutions.face_mesh
mp_segmentation = mp.solutions.selfie_segmentation

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.65,
    min_tracking_confidence=0.6
)

face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.6
)

segmenter = mp_segmentation.SelfieSegmentation(model_selection=1)

cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_AVFOUNDATION)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera permissions.")

absorbing = False
animation_start = 0.0
last_trigger = 0.0
last_eye = None

# ---------------- GESTURE DETECTION ----------------

def finger_up(hand, tip, pip):
    return hand.landmark[tip].y < hand.landmark[pip].y

def is_v_sign(hand):
    index_up = finger_up(hand, 8, 6)
    middle_up = finger_up(hand, 12, 10)
    ring_down = hand.landmark[16].y > hand.landmark[14].y
    pinky_down = hand.landmark[20].y > hand.landmark[18].y
    return index_up and middle_up and ring_down and pinky_down

# ---------------- VORTEX DRAWING ----------------

def draw_vortex(frame, center, progress):
    h, w = frame.shape[:2]
    cx, cy = center
    overlay = frame.copy()

    max_radius = int(min(w, h) * 0.34)
    rotation = progress * math.pi * 9

    for band in range(6):
        phase = rotation + band * math.pi / 3
        points = []

        for step in range(220):
            t = step / 219
            radius = max_radius * (0.12 + 0.88 * t)
            angle = phase + t * math.pi * 5.0

            x = int(cx + radius * math.cos(angle))
            y = int(cy + radius * math.sin(angle))

            points.append((x, y))

        if len(points) > 1:
            thickness = 2 + band % 3
            cv2.polylines(
                overlay,
                [np.array(points, dtype=np.int32)],
                False,
                (20, 20, 20),
                thickness,
                cv2.LINE_AA
            )

    # Dark center, kept small so the face remains visible initially
    cv2.circle(overlay, (cx, cy), max(3, int(8 + progress * 18)),
               (10, 10, 10), -1, cv2.LINE_AA)

    return cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)

# ---------------- BODY TRANSFORMATION ----------------

def transform_person(person, alpha, center, progress):
    h, w = person.shape[:2]
    cx, cy = center

    yy, xx = np.indices((h, w), dtype=np.float32)

    dx = xx - cx
    dy = yy - cy
    radius = np.sqrt(dx * dx + dy * dy)
    angle = np.arctan2(dy, dx)

    # Inverse mapping: sample the original body farther from the eye.
    # This compresses the visible person toward the eye.
    strength = progress ** 1.4
    scale = max(0.055, 1.0 - 0.90 * strength)

    twist = strength * 2.5
    source_radius = radius / scale
    source_angle = angle - twist * np.exp(-radius / max(1, min(w, h) * 0.35))

    map_x = cx + source_radius * np.cos(source_angle)
    map_y = cy + source_radius * np.sin(source_angle)

    warped = cv2.remap(
        person,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    warped_alpha = cv2.remap(
        alpha,
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0
    )

    # Fade the warped body during the final part of absorption.
    fade = np.clip((1.0 - progress) / 0.30, 0.0, 1.0)
    warped_alpha *= fade

    return warped, warped_alpha

# ---------------- MAIN LOOP ----------------

print("KAMUI LIVE is running.")
print("Show a V sign to activate the effect.")
print("Press ESC to exit.")

while True:
    success, frame = cap.read()

    if not success:
        print("Camera frame not received.")
        break

    frame = cv2.flip(frame, 1)
    h, w = frame.shape[:2]

    # Detect hands, face and person
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    hand_result = hands.process(rgb)
    face_result = face_mesh.process(rgb)
    seg_result = segmenter.process(rgb)

    # Build a white background and extract the person
    white = np.full((h, w, 3), WHITE_BACKGROUND, dtype=np.uint8)

    mask = seg_result.segmentation_mask
    alpha = np.clip((mask - 0.25) / 0.55, 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha.astype(np.float32), (7, 7), 0)

    person = frame.astype(np.float32)
    alpha_3 = alpha[:, :, None]

    normal_composite = (
        person * alpha_3 +
        white.astype(np.float32) * (1.0 - alpha_3)
    ).clip(0, 255).astype(np.uint8)

    # Track eye center
    eye = None

    if face_result.multi_face_landmarks:
        face = face_result.multi_face_landmarks[0]

        # Iris center landmark; mirrored preview means this is a provisional
        # eye choice. We will verify the anatomical side after testing.
        iris = face.landmark[468]
        eye = (int(iris.x * w), int(iris.y * h))
        last_eye = eye

    elif last_eye is not None:
        eye = last_eye

    # Detect a fresh V-sign activation
    v_detected = False

    if hand_result.multi_hand_landmarks:
        hand = hand_result.multi_hand_landmarks[0]
        v_detected = is_v_sign(hand)

        mp.solutions.drawing_utils.draw_landmarks(
            normal_composite,
            hand,
            mp_hands.HAND_CONNECTIONS
        )

    now = time.time()

    if v_detected and not absorbing and now - last_trigger > COOLDOWN and eye:
        absorbing = True
        animation_start = now
        last_trigger = now

    output = normal_composite.copy()

    if absorbing and eye:
        progress = min((now - animation_start) / ABSORB_DURATION, 1.0)

        warped_person, warped_alpha = transform_person(
            frame,
            alpha,
            eye,
            progress
        )

        # Keep the white background and composite the transformed person.
        output = (
            warped_person.astype(np.float32) * warped_alpha[:, :, None] +
            white.astype(np.float32) * (1.0 - warped_alpha[:, :, None])
        ).clip(0, 255).astype(np.uint8)

        output = draw_vortex(output, eye, progress)

        if progress >= 1.0:
            absorbing = False
            last_eye = None
            output = white.copy()

    # UI
    status = "KAMUI ACTIVATED" if absorbing else "SHOW V SIGN"
    cv2.putText(
        output,
        status,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (30, 30, 30),
        2,
        cv2.LINE_AA
    )

    cv2.imshow("KAMUI - Live Effect", output)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
hands.close()
face_mesh.close()
segmenter.close()
cv2.destroyAllWindows()
