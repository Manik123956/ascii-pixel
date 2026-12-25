import cv2
import pygame
import numpy as np
import sys
from pathlib import Path


VIDEO_PATH = Path(__file__).with_name("eye.mp4")

ASCII_CHARS = " .'`-:=+*#%@"

FONT_SIZE = 10

SATURATION_BOOST = 1.65
BRIGHTNESS_BOOST = 1.08
CONTRAST_BOOST = 1.12
GAMMA = 0.85

WINDOW_WIDTH = 1200
WINDOW_HEIGHT = 800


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
    print(f"Cannot open video: {VIDEO_PATH}")
    pygame.quit()
    sys.exit(1)

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    fps = 30

ret, frame = cap.read()

if not ret:
    print("No video frames found!")
    cap.release()
    pygame.quit()
    sys.exit(1)


fullscreen = True
paused = False
running = True

screen = None
cols = 0
rows = 0

max_index = len(ASCII_CHARS) - 1


clahe = cv2.createCLAHE(
    clipLimit=1.8,
    tileGridSize=(8, 8)
)


gamma_table = np.array(
    [
        ((i / 255.0) ** GAMMA) * 255
        for i in range(256)
    ]
).clip(0, 255).astype(np.uint8)


def set_display():

    global screen, cols, rows

    if fullscreen:

        screen = pygame.display.set_mode(
            (0, 0),
            pygame.FULLSCREEN
        )

    else:

        screen = pygame.display.set_mode(
            (WINDOW_WIDTH, WINDOW_HEIGHT),
            pygame.RESIZABLE
        )

    screen_width, screen_height = screen.get_size()

    cols = max(1, screen_width // CELL_W)
    rows = max(1, screen_height // CELL_H)

    pygame.display.set_caption(
        "Enhanced Color ASCII V2 | "
        "F: Fullscreen | SPACE: Pause | Q/ESC: Exit"
    )



def enhance_frame(frame):

    # Improve original frame contrast
    lab = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2LAB
    )

    l_channel, a_channel, b_channel = cv2.split(lab)

    l_channel = clahe.apply(l_channel)

    lab = cv2.merge(
        (l_channel, a_channel, b_channel)
    )

    enhanced = cv2.cvtColor(
        lab,
        cv2.COLOR_LAB2BGR
    )

    # Improve saturation
    hsv = cv2.cvtColor(
        enhanced,
        cv2.COLOR_BGR2HSV
    )

    h, s, v = cv2.split(hsv)

    s = np.clip(
        s.astype(np.float32) * SATURATION_BOOST,
        0,
        255
    ).astype(np.uint8)

    # Brightness correction
    v = cv2.convertScaleAbs(
        v,
        alpha=BRIGHTNESS_BOOST,
        beta=3
    )

    hsv = cv2.merge((h, s, v))

    enhanced = cv2.cvtColor(
        hsv,
        cv2.COLOR_HSV2BGR
    )

    # Apply gamma correction
    enhanced = cv2.LUT(
        enhanced,
        gamma_table
    )

    return enhanced



def render_ascii(frame):

    screen.fill((0, 0, 0))

    # Enhance original video
    enhanced = enhance_frame(frame)

    # Resize for ASCII display
    small = cv2.resize(
        enhanced,
        (cols, rows),
        interpolation=cv2.INTER_AREA
    )

    # Calculate grayscale brightness
    gray = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2GRAY
    )

    # Improve character contrast
    gray = cv2.convertScaleAbs(
        gray,
        alpha=CONTRAST_BOOST,
        beta=0
    )

    # Convert BGR to RGB
    rgb = cv2.cvtColor(
        small,
        cv2.COLOR_BGR2RGB
    )

    # Generate ASCII characters
    for y in range(rows):

        for x in range(cols):

            brightness = int(gray[y, x])

            index = int(
                brightness / 255 * max_index
            )

            index = min(index, max_index)

            char = ASCII_CHARS[index]

            if char == " ":
                continue

            r, g, b = rgb[y, x]

            # Slight color enhancement
            color = (
                min(255, int(r)),
                min(255, int(g)),
                min(255, int(b))
            )

            text = font.render(
                char,
                True,
                color
            )

            screen.blit(
                text,
                (
                    x * CELL_W,
                    y * CELL_H
                )
            )



set_display()

clock = pygame.time.Clock()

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

                # Fullscreen ON/OFF
                elif event.key == pygame.K_f:

                    fullscreen = not fullscreen
                    set_display()

                # Pause / Resume
                elif event.key == pygame.K_SPACE:

                    paused = not paused

        if not running:
            break

        # Render current frame
        render_ascii(frame)

        # Read next frame
        if not paused:

            ret, frame = cap.read()

            if not ret:
                break

        pygame.display.flip()

        clock.tick(
            0 if paused else fps
        )

finally:

    cap.release()
    pygame.quit()