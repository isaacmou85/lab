"""
Lab3 - Image Processing 
"""

import os
import numpy as np
import cv2
import skimage.io as skio
from PIL import Image
from matplotlib import pyplot as plt


# =============================================================================
# Configuration and Paths
# =============================================================================
ROOT_DIR = os.path.dirname(__file__)
IMAGE_PATH = os.path.join(ROOT_DIR, "lenna.png")
OUTPUT_DIR = os.path.join(ROOT_DIR, "images")

# Create output directory if not exists
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =============================================================================
# 1. Image Loading
# =============================================================================
def load_image_three_ways(path):
    """Load image using three different libraries: PIL, skimage, OpenCV"""
    # PIL
    img_pil = Image.open(path)
    
    # skimage
    img_skimage = skio.imread(path)
    
    # OpenCV (BGR -> RGB)
    img_opencv = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    
    return img_pil, img_skimage, img_opencv


# =============================================================================
# 2. Image Information Inspection
# =============================================================================
def inspect_image(img_pil):
    """Inspect basic image information"""
    print("\n=== PIL Image Info ===")
    print(f"Format: {img_pil.format}")
    print(f"Size (W, H): {img_pil.size}")
    print(f"Mode: {img_pil.mode}")
    
    # Convert to numpy array
    img_array = np.array(img_pil)
    
    print("\n=== NumPy Array Info ===")
    print(f"Type: {type(img_array)}")
    print(f"Dtype: {img_array.dtype}")
    print(f"Shape (H, W, C): {img_array.shape}")
    
    return img_array


def split_channels(img_array):
    """Separate RGB into three channels"""
    R = img_array[:, :, 0]
    G = img_array[:, :, 1]
    B = img_array[:, :, 2]
    return R, G, B


# =============================================================================
# 3. Color Transformation: Cool Tone (Pixel Inversion)
# =============================================================================
def make_cool_color(img_array):
    """Generate cool-toned image by pixel inversion"""
    return 255 - img_array


# =============================================================================
# 4. Manual Image Transformations
# =============================================================================
def resize_down_manual(img_array, scale=2):
    """Manual implementation: downsample image (nearest neighbor sampling)"""
    h, w, c = img_array.shape
    new_h, new_w = h // scale, w // scale
    
    result = np.zeros((new_h, new_w, c), dtype=np.uint8)
    
    for i in range(new_h):
        for j in range(new_w):
            result[i, j, :] = img_array[i * scale, j * scale, :]
    
    return result


def resize_up_manual(img_array, scale=2):
    """Manual implementation: upsample image (nearest neighbor interpolation)"""
    h, w, c = img_array.shape
    new_h, new_w = h * scale, w * scale
    
    result = np.zeros((new_h, new_w, c), dtype=np.uint8)
    
    for i in range(new_h):
        for j in range(new_w):
            src_i = i // scale
            src_j = j // scale
            result[i, j, :] = img_array[src_i, src_j, :]
    
    return result


def rotate_cw_90_manual(img_array):
    """Manual implementation: rotate image 90 degrees clockwise"""
    h, w, c = img_array.shape
    result = np.zeros((w, h, c), dtype=np.uint8)
    
    for i in range(w):
        for j in range(h):
            result[i, j, :] = img_array[h - 1 - j, i, :]
    
    return result


# =============================================================================
# 5. OpenCV Built-in Transformations
# =============================================================================
def opencv_transforms(img_array):
    """Use OpenCV built-in functions for various transformations"""
    results = {}
    
    # Rotate 90 degrees clockwise
    results['rotate_90_cw'] = cv2.rotate(img_array, cv2.ROTATE_90_CLOCKWISE)
    
    # Flip vertically
    results['flip_vertical'] = cv2.flip(img_array, 0)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    results['gray'] = gray
    
    # OTSU binarization
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_OTSU)
    results['binary'] = binary
    
    return results


def resize_with_pil(img_array, target_size=(800, 300)):
    """Resize using PIL with bicubic interpolation"""
    img_pil = Image.fromarray(img_array)
    resized = img_pil.resize(target_size, Image.BICUBIC)
    return np.array(resized)


# =============================================================================
# 6. Visualization and Saving Helper Functions
# =============================================================================
def save_image(img_array, filename, cmap=None):
    """Save image to output directory"""
    output_path = os.path.join(OUTPUT_DIR, filename)
    
    if img_array.ndim == 2:  # Grayscale image
        Image.fromarray(img_array).save(output_path)
    else:  # RGB image
        Image.fromarray(img_array.astype(np.uint8)).save(output_path)
    
    print(f"Saved: {filename}")
    return output_path


def show_image(title, img_array, cmap=None):
    """Display a single image"""
    plt.figure(figsize=(8, 6))
    plt.imshow(img_array, cmap=cmap)
    plt.title(title)
    plt.axis('off')
    plt.tight_layout()


def show_images_grid(images_dict, cols=3):
    """Display multiple images in a grid layout"""
    n = len(images_dict)
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    axes = axes.flatten() if n > 1 else [axes]
    
    for idx, (title, img) in enumerate(images_dict.items()):
        if img.ndim == 2:  # Grayscale image
            axes[idx].imshow(img, cmap='gray')
        else:
            axes[idx].imshow(img)
        axes[idx].set_title(title)
        axes[idx].axis('off')
    
    # Hide extra subplots
    for idx in range(n, len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()


# =============================================================================
# Main Demo Program
# =============================================================================
def main():
    """Main function: demonstrate all features and save results"""
    print("=" * 60)
    print("Lab3: Image Processing Demo")
    print("=" * 60)
    
    # 1. Load local image directly
    print("\n[Step 1] Loading local image...")
    img_path = IMAGE_PATH
    print(f"Image path: {img_path}")
    
    # Use PIL to load image
    img_pil = Image.open(img_path)
    img_array = np.array(img_pil)
    print(f"Image loaded successfully. Shape: {img_array.shape}")
    
    # Save original image
    print("\n[Step 2] Saving results...")
    Image.fromarray(img_array).save(os.path.join(OUTPUT_DIR, "01_original.png"))
    print("Saved: 01_original.png")
    
    # 3. Split channels
    R, G, B = split_channels(img_array)
    Image.fromarray(R).save(os.path.join(OUTPUT_DIR, "02_channel_R.png"))
    print("Saved: 02_channel_R.png")
    Image.fromarray(G).save(os.path.join(OUTPUT_DIR, "03_channel_G.png"))
    print("Saved: 03_channel_G.png")
    Image.fromarray(B).save(os.path.join(OUTPUT_DIR, "04_channel_B.png"))
    print("Saved: 04_channel_B.png")
    
    # 4. Cool color transformation
    cool_array = make_cool_color(img_array)
    Image.fromarray(cool_array).save(os.path.join(OUTPUT_DIR, "05_cool_color.png"))
    print("Saved: 05_cool_color.png")
    
    # 5. Manual transformations
    cool_small = resize_down_manual(cool_array, scale=2)
    Image.fromarray(cool_small).save(os.path.join(OUTPUT_DIR, "06_downsample_2x.png"))
    print("Saved: 06_downsample_2x.png")
    
    cool_large_2x = resize_up_manual(cool_array, scale=2)
    Image.fromarray(cool_large_2x).save(os.path.join(OUTPUT_DIR, "07_upsample_2x.png"))
    print("Saved: 07_upsample_2x.png")
    
    print("Processing: 08_upsample_10x.png (this may take a while)...")
    cool_large_10x = resize_up_manual(cool_array, scale=10)
    Image.fromarray(cool_large_10x).save(os.path.join(OUTPUT_DIR, "08_upsample_10x.png"))
    print("Saved: 08_upsample_10x.png")
    
    cool_rotate = rotate_cw_90_manual(cool_array)
    Image.fromarray(cool_rotate).save(os.path.join(OUTPUT_DIR, "09_rotate_90_manual.png"))
    print("Saved: 09_rotate_90_manual.png")
    
    # 6. OpenCV transformations
    cv_results = opencv_transforms(cool_array)
    Image.fromarray(cv_results['rotate_90_cw']).save(os.path.join(OUTPUT_DIR, "10_rotate_90_opencv.png"))
    print("Saved: 10_rotate_90_opencv.png")
    
    Image.fromarray(cv_results['flip_vertical']).save(os.path.join(OUTPUT_DIR, "11_flip_vertical.png"))
    print("Saved: 11_flip_vertical.png")
    
    Image.fromarray(cv_results['gray']).save(os.path.join(OUTPUT_DIR, "12_grayscale.png"))
    print("Saved: 12_grayscale.png")
    
    Image.fromarray(cv_results['binary']).save(os.path.join(OUTPUT_DIR, "13_binary_otsu.png"))
    print("Saved: 13_binary_otsu.png")
    
    # 7. Bicubic interpolation
    cool_bicubic = resize_with_pil(cool_array, (800, 300))
    Image.fromarray(cool_bicubic).save(os.path.join(OUTPUT_DIR, "14_bicubic_resize.png"))
    print("Saved: 14_bicubic_resize.png")
    

if __name__ == "__main__":
    main()
