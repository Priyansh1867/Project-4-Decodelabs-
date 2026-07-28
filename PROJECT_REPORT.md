# Project 4 Report: Basic Text Recognition

## Aim

Build a simple Python program that extracts readable text from an image using a pre-trained OCR model.

## Method

The program uses OpenCV to convert the image to grayscale, remove a small amount of noise with Gaussian blur, and apply adaptive thresholding. RapidOCR then returns each detected text line with its bounding box and confidence. The program keeps only lines at or above 45% confidence and draws these boxes on the output image.

## Input and output

The input is an image containing printed text. The output is the recognised text, word confidence values, a preprocessed image, and an annotated image with bounding boxes.

## Result

The project demonstrates a complete recognition pipeline without training a model from scratch. Run `python main.py --demo` to generate a repeatable sample input and test the pipeline.

## Conclusion

Pre-trained OCR makes text recognition practical for a small project. Accuracy is best for clear, high-contrast printed text.
