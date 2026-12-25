import cv2
import pygame
import numpy as np
import sys
from pathlib import Path

VIDEO_PATH = Path(__file__).with_name("eye.mp4")

# Dark to bright character mapping
ASCII_CHARS = " .'`^,:;Il!i~+_-?][}{1)(|tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"

FONT_SIZE = 10

# Image enhancement settings
CONTRAST = 1.15
BRIGHTNESS = 1.05
GAMMA = 0.90


pygame.init()

font = pygame.font.SysFont(
    "Courier New",
    FONT_SIZE,
    bold=True
)

CELL_W = font.size("A")[0]
CELL_H = font.get_linesize()


cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    print(f"Error: Cannot open video: {VIDEO_PATH}")
    pygame.quit()
    sys.exit(1)

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

ret, frame = cap.read()

if not ret:
    print("No frames found!")
    cap.release()
    pygame.quit()
    sys.exit(1)


def detect_content(frame):

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    _, mask = cv2.threshold(
        gray,
        15,
        255,
        cv2.THRESH_BINARY
    )

    points = cv2.findNonZero(mask)

    if points is None:
        return 0, 0, frame.shape[1], frame.shape[0]

    x, y, w, h = cv2.boundingRect(points)

    return x, y, w, h


crop_x, crop_y, crop_w, crop_h = detect_content(frame)


gamma_table = np.array(
    [
        ((i / 255.0) ** (1.0 / GAMMA)) * 255
        for i in range(256)
    ],
    dtype=np.uint8
)

fullscreen = True
paused = False
running = True

screen = None

cols = 0
rows = 0


def set_display():

    global screen, cols, rows

    if fullscreen:

        screen = pygame.display.set_mode(
            (0, 0),
            pygame.FULLSCREEN
        )

    else:

        screen = pygame.display.set_mode(
            (1200, 800),
            pygame.RESIZABLE
        )

    screen_w, screen_h = screen.get_size()

    cols = max(1, screen_w // CELL_W)
    rows = max(1, screen_h // CELL_H)

    pygame.display.set_caption(
        "ASCII Video Player | "
        "F: Fullscreen | SPACE: Pause | Q/ESC: Exit"
    )


set_display()

clock = pygame.time.Clock()

char_cache = {}

for char in ASCII_CHARS:

    char_cache[char] = font.render(
        char,
        True,
        (255, 255, 255)
    )

num_chars = len(ASCII_CHARS) - 1


def enhance_image(gray):

    # Improve local contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Improve brightness and contrast
    enhanced = cv2.convertScaleAbs(
        enhanced,
        alpha=CONTRAST,
        beta=int((BRIGHTNESS - 1) * 100)
    )

    # Gamma correction
    enhanced = cv2.LUT(
        enhanced,
        gamma_table
    )

    return enhanced


def render_ascii(frame):

    # Crop black borders
    cropped = frame[
        crop_y:crop_y + crop_h,
        crop_x:crop_x + crop_w
    ]

    # Convert to grayscale
    gray = cv2.cvtColor(
        cropped,
        cv2.COLOR_BGR2GRAY
    )

    # Resize to screen grid
    small = cv2.resize(
        gray,
        (cols, rows),
        interpolation=cv2.INTER_AREA
    )

    # Enhance image
    small = enhance_image(small)

    # Generate ASCII characters
    for y in range(rows):

        for x in range(cols):

            brightness = int(small[y, x])

            index = int(
                brightness / 255 * num_chars
            )

            index = max(
                0,
                min(index, num_chars)
            )

            char = ASCII_CHARS[index]

            if char != " ":

                screen.blit(
                    char_cache[char],
                    (x * CELL_W, y * CELL_H)
                )



try:

    while running:

        # Handle events
        for event in pygame.event.get():

            if event.type == pygame.QUIT:

                running = False

            elif event.type == pygame.VIDEORESIZE:

                if not fullscreen:
                    set_display()

            elif event.type == pygame.KEYDOWN:

                # Exit
                if event.key in (
                    pygame.K_ESCAPE,
                    pygame.K_q
                ):

                    running = False

                # Fullscreen toggle
                elif event.key == pygame.K_f:

                    fullscreen = not fullscreen
                    set_display()

                # Pause / Resume
                elif event.key == pygame.K_SPACE:

                    paused = not paused

        if not running:
            break

        screen.fill((0, 0, 0))

        if not paused:

            if not ret:
                break

            render_ascii(frame)

            # Read next frame
            ret, frame = cap.read()

        pygame.display.flip()

        # Avoid unnecessary CPU usage while paused
        if paused:
            clock.tick(30)
        else:
            clock.tick(fps)


finally:

    cap.release()
    pygame.quit()