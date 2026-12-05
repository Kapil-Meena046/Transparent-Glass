
import cv2
import numpy as np
import math

WIDTH, HEIGHT = 900, 700
CENTER = np.array([WIDTH // 2, HEIGHT // 2], dtype=float)

# Each tendril has two control points and an endpoint
PATHS = [
    ([100, -220], [330, -300], [390, -40]),
    ([180, 80], [340, 260], [310, 420]),
    ([-150, 120], [-390, 260], [-470, 80]),
    ([-80, -150], [-300, -270], [-240, -390])
]

progress = 0.0
angle = 0.0


def rotate_point(point, angle):
    c = math.cos(angle)
    s = math.sin(angle)

    return np.array([
        point[0] * c - point[1] * s,
        point[0] * s + point[1] * c
    ])


def bezier(p0, p1, p2, p3, t):
    return (
        (1-t)**3 * p0
        + 3*(1-t)**2*t*p1
        + 3*(1-t)*t**2*p2
        + t**3*p3
    )


def draw_tendril(frame, controls, rotation, progress):

    p0 = CENTER.copy()

    p1 = CENTER + rotate_point(controls[0], rotation)
    p2 = CENTER + rotate_point(controls[1], rotation)
    p3 = CENTER + rotate_point(controls[2], rotation)

    samples = 180
    points = []

    for i in range(samples):
        t = i / (samples - 1)

        point = bezier(p0, p1, p2, p3, t)
        points.append(point)

    # Animate the growing ribbon
    visible = max(2, int(samples * progress))
    points = points[:visible]

    for i in range(len(points) - 1):

        t = i / samples

        # Thin at origin, wide toward the outside
        thickness = int(2 + 24 * (t ** 1.4))

        a = tuple(points[i].astype(int))
        b = tuple(points[i+1].astype(int))

        cv2.line(
            frame, a, b,
            (255, 255, 255),
            max(1, thickness),
            cv2.LINE_AA
        )


print("KAMUI: ORGANIC VORTEX ONLINE")

while True:

    frame = np.zeros(
        (HEIGHT, WIDTH, 3),
        dtype=np.uint8
    )

    progress = min(progress + 0.003, 1.0)

    for path in PATHS:
        draw_tendril(frame, path, angle, progress)

    # Vortex center
    cv2.circle(
        frame,
        tuple(CENTER.astype(int)),
        9,
        (0, 0, 255),
        -1
    )

    cv2.imshow("KAMUI - Organic Tendrils", frame)

    angle += 0.003

    if cv2.waitKey(20) & 0xFF == 27:
        break

cv2.destroyAllWindows()

print("KAMUI: OFFLINE")
