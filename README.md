# Basic Text Recognition (OCR)

This is a small Python project for **AI Project 4: Image or Text Recognition**. It follows the OCR option from the brief: it reads text from an image with a pre-trained OCR model, filters low-confidence lines, and displays the result clearly.

## What it does

1. Takes an image containing text.
2. Converts it to grayscale, applies a light blur, and uses adaptive thresholding.
3. Uses RapidOCR, a pre-trained OCR library, to recognise text lines.
4. Keeps lines with at least 45% confidence.
5. Saves the recognised text and an image with confidence-labelled boxes.

## Setup (Windows)

Install Python 3.10+, then open PowerShell in this project folder and run:

```powershell
python -m pip install -r requirements.txt
python main.py --demo
```

The `--demo` command creates `sample_input.png` automatically, so no image download is needed.

To recognise your own image:

```powershell
python main.py --image "C:\path\to\your\image.jpg"
```

## Output

After a successful run, the `results` folder contains:

- `extracted_text.txt` - recognised high-confidence text.
- `annotated_result.png` - original image with line boxes and confidence scores.
- `preprocessed_image.png` - image after OCR preprocessing.

The terminal also displays recognised text, the number of retained lines, and the average confidence.

## Simple IPO model

| Input | Process | Output |
| --- | --- | --- |
| Image with printed text | Grayscale -> blur -> adaptive threshold -> RapidOCR -> confidence filter | Extracted text, confidence scores, and labelled boxes |

## Libraries

- **OpenCV** - image preprocessing and drawing bounding boxes.
- **RapidOCR** - pre-trained OCR model and confidence scores.
- **Pillow** - creates the built-in demo image.

## Limitations

This basic version works best with clear printed English text on a plain background. Handwriting, very small text, tilted photographs, and low-light images may need stronger preprocessing or a trained deep-learning model.
