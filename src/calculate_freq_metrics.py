import os
import json
import numpy as np
import cv2
from tqdm import tqdm
import argparse
from glob import glob
from multiprocessing import Pool

def calculate_metrics(image_path):
    try:
        # Read image
        img = cv2.imread(image_path)
        if img is None:
            return None
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # 1. Sharpness: Variance of Laplacian
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # 2. Brightness: Mean intensity
        brightness = np.mean(gray)
        
        # 3. Contrast: RMS Contrast (Standard Deviation of pixel intensities)
        contrast = gray.std()
        
        # 4. Texture / High Frequency Energy (FFT based)
        f = np.fft.fft2(gray)
        fshift = np.fft.fftshift(f)
        magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-6)
        
        h, w = gray.shape
        cy, cx = h//2, w//2
        
        # Define high frequency region (e.g., outside central 25% radius)
        y, x = np.ogrid[-cy:h-cy, -cx:w-cx]
        mask = x*x + y*y > (min(h, w)//4)**2
        
        high_freq_energy = np.mean(magnitude_spectrum[mask])
        total_energy = np.mean(magnitude_spectrum)
        texture_score = high_freq_energy / (total_energy + 1e-6)

        return {
            "image_path": image_path,
            "sharpness": float(laplacian_var),
            "brightness": float(brightness),
            "contrast": float(contrast),
            "texture": float(texture_score)
        }
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

"""
python /root/calculate_freq_metrics.py --input_dir /root/autodl-tmp/swift/train-set/new_illustrations --output_file /root/autodl-tmp/swift/train-set/freq_metrics.json
"""

def main():
    parser = argparse.ArgumentParser(description="Calculate frequency domain metrics for images.")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing images")
    parser.add_argument("--output_file", type=str, default="freq_metrics.json", help="Output JSON file")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker processes")
    args = parser.parse_args()

    # Find all images
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_files = []
    for ext in extensions:
        image_files.extend(glob(os.path.join(args.input_dir, "**", ext), recursive=True))
    
    print(f"Found {len(image_files)} images.")
    
    results = []
    with Pool(args.workers) as p:
        for res in tqdm(p.imap_unordered(calculate_metrics, image_files), total=len(image_files)):
            if res:
                results.append(res)
                
    with open(args.output_file, 'w') as f:
        json.dump(results, f, indent=2)
        
    print(f"Saved metrics to {args.output_file}")

if __name__ == "__main__":
    main()
