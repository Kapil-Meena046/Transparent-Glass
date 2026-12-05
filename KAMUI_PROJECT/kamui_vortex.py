
import cv2
import numpy as np

# =====================================
# KAMUI - FAST SIX-BAND VORTEX
# =====================================

WIDTH = 900
HEIGHT = 700

CX = WIDTH // 2
CY = HEIGHT // 2

angle_offset = 0.0
expansion = 0.0

# Six spiral bands
BANDS = 6

print("KAMUI: SIX-BAND VORTEX ONLINE")

# Precalculate coordinate grid
y, x = np.indices((HEIGHT, WIDTH))

dx = x - CX
dy = y - CY

radius = np.sqrt(dx**2 + dy**2)
angle = np.arctan2(dy, dx)

while True:

    frame = np.zeros(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8
    )

    # Irregular organic movement
    irregularity = (
        0.20 * np.sin(angle * 5 + radius * 0.009)
        + 0.10 * np.sin(angle * 3 - radius * 0.015)
    )

    # Six broad spiral bands
    phase = (
        angle * BANDS
        - radius * 0.018
        + angle_offset
        + irregularity
    )

    wave = np.sin(phase)

    # Thin near center, wider toward outside
    band_width = 0.10 + 0.30 * (
        radius / 340
    ) ** 1.5

    # Create spiral mask
    vortex_mask = (
        (np.abs(wave) < band_width)
        & (radius > 12)
        & (radius < 340 + expansion * 80)
    )

    frame[vortex_mask] = (255, 255, 255)

    # Red vortex center
    cv2.circle(
        frame,
        (CX, CY),
        9,
        (0, 0, 255),
        -1
    )

    cv2.putText(
        frame,
        "KAMUI VORTEX",
        (CX + 18, CY - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )

    cv2.imshow(
        "KAMUI - Six Band Vortex",
        frame
    )

    # Faster rotation
    angle_offset += 0.085

    # Gradually expand
    expansion = min(expansion + 0.001, 1.0)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cv2.destroyAllWindows()

print("KAMUI: VORTEX OFFLINE")
