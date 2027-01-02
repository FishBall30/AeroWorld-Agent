"""Build an ICO whose six independently rasterized frames are all PNGs."""
from io import BytesIO
from pathlib import Path
import struct

from PIL import Image, ImageDraw

ICON = Path(__file__).with_name("assets") / "aeroworld.ico"
SIZES = (16, 32, 48, 64, 128, 256)


def render(size):
    # Coordinates use a 256-unit design grid. Enlarge small strokes optically.
    scale = max(2, size // 64)
    image = Image.new("RGBA", (256 * scale, 256 * scale))
    draw = ImageDraw.Draw(image)
    compact = size <= 32
    white, mint, navy = "#F1FAFF", "#63FBE2", "#072753"

    def box(x, y, r):
        return tuple(scale * a for a in (x-r, y-r, x+r, y+r))

    def points(seq):
        return [(x * scale, y * scale) for x, y in seq]

    def line(seq, color, width):
        draw.line(points(seq), color, scale * width, joint="curve")

    def dot(x, y, radius, color):
        draw.ellipse(box(x, y, radius), fill=color)

    draw.rounded_rectangle(box(128, 128, 126), radius=scale * 54, fill="#061D40")
    shield = [(128, 20), (230, 57), (224, 143), (207, 179), (174, 211),
              (128, 238), (82, 211), (49, 179), (32, 143), (26, 57)]
    draw.polygon(points(shield), fill=navy)
    draw.polygon(points(shield[:6]), fill="#0B4984")
    line([*shield, shield[0], shield[1]], mint, 11 if compact else 8)
    # Radio paths converge below the airframe. Show one junction at 16 px.
    for x, y in [(73, 150), (183, 150)]:
        line([(x, y), (128, 195)], mint, 9 if compact else 6)
    if not compact:
        line([(73, 150), (183, 150)], "#28ADCE", 4)
        line([(128, 125), (128, 194)], "#28ADCE", 5)
        line([(50, 66), (128, 38), (205, 66)], "#1985A5", 3)
        dot(128, 39, 6, mint)
    dot(128, 195, 13 if compact else 10, mint)
    for a, b in [(1, 1), (1, -1)]:
        line([(128-55*a, 112-36*b), (128+55*a, 112+36*b)], white, 17 if compact else 12)
    for x in (73, 183):
        for y in (76, 148):
            dot(x, y, 22 if compact else 21, white)
            dot(x, y, 9 if compact else 13, navy)
            if not compact:
                dot(x, y, 5, mint)
    draw.polygon(points([(128, 69), (158, 123), (128, 146), (98, 123)]), fill=white)
    draw.polygon(points([(128, 82), (150, 122), (128, 113)]), fill="#00A6AF")
    return image.resize((size, size), Image.Resampling.LANCZOS)


def build(path=ICON):
    offset = 6 + len(SIZES) * 16
    directory = bytearray(struct.pack("<HHH", 0, 1, len(SIZES)))
    payload = bytearray()
    for size in SIZES:
        frame = BytesIO()
        render(size).save(frame, format="PNG", compress_level=9)
        data = frame.getvalue()
        directory.extend(struct.pack("<BBBBHHII", size % 256, size % 256, 0, 0, 1, 32,
                                     len(data), offset + len(payload)))
        payload.extend(data)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(directory + payload)


if __name__ == "__main__":
    build()
