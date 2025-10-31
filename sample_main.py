import cv2
import numpy as np
import os
import math
import time
import matplotlib.pyplot as plt

# --- Adjustable parameters ---
input_folder = 'sample'          # Folder with your images
microns_per_pixel = 1.0           # Set pixel-to-micron scale (e.g., 1.0, 2.5, etc.)
display_delay_ms = 300            # Milliseconds to show each image

# --- Data storage for plotting ---
distances = []
filenames = []

for file in sorted(os.listdir(input_folder)):
    if file.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff")):
        path = os.path.join(input_folder, file)
        img = cv2.imread(path)
        if img is None:
            continue

        # Convert to grayscale + blur
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)

        # Find brightest pixel (laser)
        _, _, _, max_loc = cv2.minMaxLoc(gray)
        laser_x, laser_y = max_loc

        # Image center
        h, w = gray.shape
        center_x, center_y = w // 2, h // 2

        # Distance from center (converted to microns)
        dx = (laser_x - center_x) * microns_per_pixel
        dy = (center_y - laser_y) * microns_per_pixel  # invert Y
        dist = math.sqrt(dx ** 2 + dy ** 2)

        distances.append(dist)
        filenames.append(file)

        print(f"{file}: Laser at ({dx:.2f}, {dy:.2f}) µm | Distance = {dist:.2f} µm")

        # Visualization
        vis = img.copy()
        cv2.circle(vis, (center_x, center_y), 5, (0, 255, 0), -1)
        cv2.putText(vis, "(0,0)", (center_x + 10, center_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.circle(vis, (laser_x, laser_y), 5, (0, 0, 255), -1)
        cv2.line(vis, (center_x, center_y), (laser_x, laser_y), (255, 0, 0), 2)

        # Label distance in microns
        mid_x = (center_x + laser_x) // 2
        mid_y = (center_y + laser_y) // 2 - 10
        cv2.putText(vis, f"{dist:.1f} µm", (mid_x, mid_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        cv2.imshow("Laser Detection (µm scale)", vis)
        cv2.waitKey(display_delay_ms)

cv2.destroyAllWindows()

# --- Plot distances ---
plt.figure(figsize=(10, 5))
plt.plot(range(1, len(distances)+1), distances, marker='o')
plt.title("Laser Displacement from Center")
plt.xlabel("Image Index")
plt.ylabel(f"Distance (µm) [1 px = {microns_per_pixel} µm]")
plt.grid(True)
plt.show()
