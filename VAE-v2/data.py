import numpy as np
from PIL import Image
import os

os.makedirs("./dot_data", exist_ok=True)

def generate_white_dot_dataset(
    num_samples: int,
    image_size: int = 64,
    dot_radius: int = 5,
    normalize: bool = True
):
    """
    Generate a dataset of black-and-white images, each containing
    a single white dot (filled circle) on a black background.

    Args:
        num_samples: number of images to generate
        image_size: both width and height of each square image (pixels)
        dot_radius: radius of the white dot in pixels
        normalize: if True, return x,y in [0,1], else in pixel coords

    Returns:
        images: np.ndarray of shape (num_samples, image_size, image_size), dtype=np.uint8
                pixel values are 0 (black) or 255 (white)
        labels: np.ndarray of shape (num_samples, 2), dtype=float
                x and y positions of the dot center (normalized or in pixels)
    """
    images = np.zeros((num_samples, image_size, image_size), dtype=np.uint8)
    labels = np.zeros((num_samples, 2), dtype=np.float32)

    # Precompute a grid of pixel coordinates
    ys, xs = np.ogrid[0:image_size, 0:image_size]

    for i in range(num_samples):
        # Sample center so the full dot stays inside the image
        x = np.random.randint(dot_radius, image_size - dot_radius)
        y = np.random.randint(dot_radius, image_size - dot_radius)

        # Record (normalized) or raw pixel positions
        if normalize:
            labels[i, 0] = x / (image_size - 1)
            labels[i, 1] = y / (image_size - 1)
        else:
            labels[i, 0] = x
            labels[i, 1] = y

        # Create circular mask and draw the dot
        mask = (xs - x)**2 + (ys - y)**2 <= dot_radius**2
        images[i][mask] = 255

    return images, labels


if __name__ == "__main__":
    # Generate 10 000 samples of 64×64 images with radius-3 dot
    imgs, coords = generate_white_dot_dataset(20, image_size=64, dot_radius=5)

    # Example: save the first 5 images to disk
    n_images=imgs.shape[0]
    for idx in range(n_images):
        img = Image.fromarray(imgs[idx])
        img.save(f"./dot_data/dot_{idx:03d}.png")
        print(f"Saved dot_{idx:03d}.png at position {coords[idx]}")
