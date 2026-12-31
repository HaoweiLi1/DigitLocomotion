"""Package actual simulator frames into README previews; requires system ffmpeg."""

import argparse
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from record_demos import CLIPS

NAMES = [name for name, _, _, _ in CLIPS]


def run(*args) -> None:
    """Invoke FFmpeg for one preview or video."""
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *map(str, args)],
        check=True,
    )


def main() -> None:
    """Build the showcase and preview images in the specified demo directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("data/demos"))
    media = parser.parse_args().output.resolve() / "media"
    concat = media / "clips.list"
    concat.write_text("".join(f"file '{name}.mp4'\n" for name in NAMES))
    run(
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        concat,
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        media / "digit-showcase.mp4",
    )
    concat.unlink()
    for name in NAMES:
        run(
            "-ss",
            "1" if name == "walking" else "0",
            "-i",
            media / f"{name}.mp4",
            "-t",
            "5" if name == "walking" else "4",
            "-filter_complex",
            "fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse",
            media / f"{name}.gif",
        )
    # Show the drop just before impact, so the poster also shows the release height.
    run(
        "-ss",
        "0.25",
        "-i",
        media / "drop-contact.mp4",
        "-frames:v",
        "1",
        "-update",
        "1",
        media / "drop-contact.png",
    )
    board = Image.new("RGB", (1280, 1205), "#122538")
    draw = ImageDraw.Draw(board)
    try:
        title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 48)
    except OSError:
        title_font = ImageFont.load_default(48)
    draw.text((32, 55), "Digit in PyBullet", fill="white", font=title_font, anchor="lm")
    for i, name in enumerate(NAMES):
        img = Image.open(media / f"{name}.png").resize((616, 347), Image.Resampling.LANCZOS)
        board.paste(img, (16 + (i % 2) * 632, 110 + (i // 2) * 366))
    board.save(media / "overview.png")


if __name__ == "__main__":
    main()
