# Remove Watermark

A Python tool to remove star/sparkle watermarks from AI-generated images (e.g. Google Gemini / ImageFX).

It automatically detects the star watermark in the bottom-right corner of images and removes it using OpenCV inpainting.

## Before & After

| Before | After |
|--------|-------|
| ![before](assets/before.png) | ![after](assets/after.png) |

## Installation

```bash
git clone https://github.com/mhamzahashim/remove-watermark.git
cd remove-watermark
pip install -r requirements.txt
```

## Usage

**Single image:**

```bash
python remove_watermark.py image.png
```

This saves the cleaned image as `image_cleaned.png` in the same directory.

**Directory of images:**

```bash
python remove_watermark.py ./my-images/
```

This processes all images (`.png`, `.jpg`, `.jpeg`, `.webp`) and saves them to `./my-images/cleaned/`.

**Custom output path:**

```bash
python remove_watermark.py image.png -o output.png
python remove_watermark.py ./my-images/ -o ./output-folder/
```

**Adjust mask radius** (if watermark isn't fully removed or too much is erased):

```bash
python remove_watermark.py image.png -r 70
```

## How It Works

1. Searches the bottom-right 150x150 pixel region for bright white/blue pixels
2. Uses contour detection to find the star shape and its center
3. Creates a circular mask around the detected watermark
4. Applies two-pass inpainting (TELEA + Navier-Stokes) for clean, natural results

## Requirements

- Python 3.8+
- OpenCV
- NumPy

## License

MIT
