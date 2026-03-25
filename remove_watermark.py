import cv2
import numpy as np
import glob
import os
import argparse


def find_star_center(img, search_size=150):
    """Find the exact center of the star watermark in the bottom-right region."""
    h, w = img.shape[:2]
    roi = img[h - search_size:h, w - search_size:w]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

    # The star is bright white with possible blue tint
    white_mask = cv2.inRange(hsv, np.array([0, 0, 200]), np.array([180, 80, 255]))
    bright_mask = (gray > 180).astype(np.uint8) * 255
    star_mask = cv2.bitwise_or(white_mask, bright_mask)

    # Find contours to locate the star
    contours, _ = cv2.findContours(star_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Find the largest bright contour (likely the star)
        largest = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest)
        if M["m00"] > 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            # Convert back to full image coordinates
            return (w - search_size + cx, h - search_size + cy)

    # Fallback: assume it's near the very bottom-right corner
    return (w - 45, h - 40)


def remove_watermark(image_path, output_path, radius=55):
    """Remove star watermark from the bottom-right corner of an image."""
    img = cv2.imread(image_path)
    if img is None:
        print(f"  Skipped (not a valid image): {image_path}")
        return False

    h, w = img.shape[:2]

    # Detect the star watermark position
    cx, cy = find_star_center(img)
    print(f"  Star detected at: ({cx}, {cy}) in {w}x{h} image")

    # Create a circular mask centered on the star
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (cx, cy), radius, 255, -1)

    # Two-pass inpainting for best results
    result = cv2.inpaint(img, mask, inpaintRadius=20, flags=cv2.INPAINT_TELEA)
    result = cv2.inpaint(result, mask, inpaintRadius=12, flags=cv2.INPAINT_NS)

    # Save with appropriate format
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".png":
        cv2.imwrite(output_path, result, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    elif ext in (".jpg", ".jpeg"):
        cv2.imwrite(output_path, result, [cv2.IMWRITE_JPEG_QUALITY, 95])
    else:
        cv2.imwrite(output_path, result)

    print(f"  Saved: {output_path}")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Remove star/sparkle watermarks from AI-generated images (e.g. Google Gemini/ImageFX)."
    )
    parser.add_argument("input", help="Path to an image file or a directory of images")
    parser.add_argument(
        "-o", "--output",
        help="Output file or directory (default: <input_dir>/cleaned/)",
        default=None,
    )
    parser.add_argument(
        "-r", "--radius",
        type=int,
        default=55,
        help="Mask radius around detected watermark center (default: 55)",
    )
    args = parser.parse_args()

    input_path = args.input
    radius = args.radius

    # Single file mode
    if os.path.isfile(input_path):
        if args.output:
            out_path = args.output
        else:
            base, ext = os.path.splitext(input_path)
            out_path = f"{base}_cleaned{ext}"

        print(f"Processing: {input_path}")
        if remove_watermark(input_path, out_path, radius):
            print(f"\nDone! Cleaned image saved to: {out_path}")
        return

    # Directory mode
    if os.path.isdir(input_path):
        output_dir = args.output or os.path.join(input_path, "cleaned")
        os.makedirs(output_dir, exist_ok=True)

        extensions = ("*.png", "*.jpg", "*.jpeg", "*.webp")
        image_files = []
        for ext in extensions:
            image_files.extend(glob.glob(os.path.join(input_path, ext)))

        if not image_files:
            print(f"No images found in: {input_path}")
            return

        print(f"Found {len(image_files)} images in: {input_path}\n")

        count = 0
        for img_path in sorted(image_files):
            fname = os.path.basename(img_path)
            print(f"Processing: {fname}")
            out_path = os.path.join(output_dir, fname)
            if remove_watermark(img_path, out_path, radius):
                count += 1

        print(f"\nDone! {count} images saved to: {output_dir}")
        return

    print(f"Error: '{input_path}' is not a valid file or directory.")


if __name__ == "__main__":
    main()
