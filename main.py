"""A basic OCR project using OpenCV and Tesseract.

Run `python main.py --demo` to create a sample image, recognise its text,
and save an annotated result.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from rapidocr_onnxruntime import RapidOCR
except ModuleNotFoundError as error:
    raise SystemExit(
        f"Missing Python package: {error.name}. Run: python -m pip install -r requirements.txt"
    ) from error


MIN_CONFIDENCE = 45.0


def create_demo_image(image_path: Path) -> None:
    """Create a small, text-rich image so the project works without a download."""
    image = Image.new("RGB", (1000, 430), "white")
    draw = ImageDraw.Draw(image)

    try:
        title_font = ImageFont.truetype("arialbd.ttf", 52)
        body_font = ImageFont.truetype("arial.ttf", 34)
    except OSError:
        title_font = body_font = ImageFont.load_default()

    draw.rectangle((25, 25, 975, 405), outline="#1f4e79", width=5)
    draw.text((65, 70), "TEXT RECOGNITION DEMO", fill="#1f4e79", font=title_font)
    draw.text((65, 175), "Name: Priyansh Jain", fill="black", font=body_font)
    draw.text((65, 235), "Course: Artificial Intelligence", fill="black", font=body_font)
    draw.text((65, 295), "Project 4 - Basic OCR", fill="black", font=body_font)
    image.save(image_path)


def preprocess(image: "cv2.Mat") -> "cv2.Mat":
    """Improve contrast before OCR with grayscale, blur, and thresholding."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        10,
    )


def recognise(image_path: Path, output_dir: Path) -> None:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not open image: {image_path}")

    processed = preprocess(image)
    ocr = RapidOCR()
    # RapidOCR produces the most accurate result from the original image;
    # the high-contrast preprocessing result is also saved for inspection.
    detections, _ = ocr(image)

    lines: list[str] = []
    confidences: list[float] = []
    annotated = image.copy()

    for box, raw_text, raw_confidence in detections or []:
        text = raw_text.strip()
        confidence = float(raw_confidence) * 100
        if text and confidence >= MIN_CONFIDENCE:
            points = np.array(box, dtype=np.int32)
            x, y = points[:, 0].min(), points[:, 1].min()
            lines.append(text)
            confidences.append(confidence)
            cv2.polylines(annotated, [points], isClosed=True, color=(0, 180, 0), thickness=2)
            cv2.putText(
                annotated,
                f"{confidence:.0f}%",
                (x, max(y - 7, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 120, 0),
                1,
                cv2.LINE_AA,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "extracted_text.txt").write_text("\n".join(lines), encoding="utf-8")
    cv2.imwrite(str(output_dir / "annotated_result.png"), annotated)
    cv2.imwrite(str(output_dir / "preprocessed_image.png"), processed)

    average = sum(confidences) / len(confidences) if confidences else 0.0
    print("Recognised text:\n")
    print("\n".join(lines) or "No high-confidence text was found.")
    print(f"\nLines kept: {len(lines)} | Average confidence: {average:.1f}%")
    print(f"Results saved in: {output_dir.resolve()}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Basic OCR text-recognition project")
    parser.add_argument("--image", type=Path, help="Path to an image containing text")
    parser.add_argument(
        "--demo", action="store_true", help="Create and recognise the included demo image"
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.image and not args.demo:
        raise SystemExit("Use --demo or provide an image with --image path/to/image.png")

    image_path = args.image
    if args.demo:
        image_path = Path("sample_input.png")
        create_demo_image(image_path)
        print(f"Created demo input: {image_path.resolve()}")

    recognise(image_path, args.output)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
