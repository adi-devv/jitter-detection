import cv2
import numpy as np
import matplotlib.pyplot as plt
import glob
import os
from scipy.ndimage import gaussian_filter1d  # for smoothing

# Folder containing images
folder = "50psi_75um"

# Collect images in order
files = sorted(
    glob.glob(os.path.join(folder, "VmbImage_*.bmp")),
    key=lambda x: int(os.path.basename(x).split('_')[-1].split('.')[0])
)

intensities = []

for f in files:
    img = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    h, w = img.shape

    # Define a centered square with side = w/3
    side = w // 3
    x_center, y_center = w // 2, h // 2
    x_start, x_end = x_center - side // 2, x_center + side // 2
    y_start, y_end = y_center - side // 2, y_center + side // 2

    center_square = img[y_start:y_end, x_start:x_end]

    # Average intensity in that square region
    mean_intensity = np.mean(center_square)
    intensities.append(mean_intensity)

# Convert to numpy array
intensities = np.array(intensities)

# Smooth the data
smooth_intensity = gaussian_filter1d(intensities, sigma=8)

# Plot
plt.figure(figsize=(10,5))
plt.plot(intensities, 'o-', color='lightgray', markersize=4, label='Raw Intensity')
plt.plot(smooth_intensity, '-', color='blue', linewidth=2, label='Smoothed (Gaussian σ=8)')
plt.xlabel("Image Number", fontsize=12)
plt.ylabel("Average Intensity (Center Square, side = w/3)", fontsize=12)
plt.title("Center Square Intensity Fluctuation (Smoothed)", fontsize=14, pad=10)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
