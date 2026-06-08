import torch
from torch.utils.data import Dataset
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
import random
import torchvision.transforms as transforms

def draw_abstract_canvas(size=64):
    """
    Generates a single random abstract expressionist painting in memory.
    Draws organic shapes, lines, splines, and gradients on a canvas.
    """
    # Create a blank canvas with a random background color (dark theme slate/blues)
    bg_color = (
        random.randint(10, 30),
        random.randint(15, 35),
        random.randint(25, 55)
    )
    # Using RGBA so we can draw transparent shapes for layering "paint stroke" effects
    image = Image.new("RGBA", (size, size), bg_color + (255,))
    draw = ImageDraw.Draw(image, "RGBA")
    
    # 1. Draw a soft, glowing color gradient bubble
    glow_color = (
        random.randint(50, 250),
        random.randint(50, 250),
        random.randint(150, 255),
        random.randint(40, 100) # Alpha opacity
    )
    glow_pos = [
        random.randint(-size//2, size//2),
        random.randint(-size//2, size//2),
    ]
    glow_radius = random.randint(size//3, size)
    draw.ellipse(
        [glow_pos[0], glow_pos[1], glow_pos[0] + glow_radius*2, glow_pos[1] + glow_radius*2],
        fill=glow_color
    )

    # 2. Draw multiple layered abstract shapes (overlapping transparent polygons/circles)
    num_shapes = random.randint(3, 7)
    for _ in range(num_shapes):
        shape_type = random.choice(["circle", "polygon", "line"])
        shape_color = (
            random.randint(30, 255),  # Red
            random.randint(30, 255),  # Green
            random.randint(30, 255),  # Blue
            random.randint(30, 120)   # Alpha (transparency)
        )
        
        if shape_type == "circle":
            r = random.randint(4, size // 3)
            cx = random.randint(r, size - r)
            cy = random.randint(r, size - r)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=shape_color)
            
        elif shape_type == "polygon":
            # Generate random vertices for a triangle or quadrilateral
            num_points = random.choice([3, 4])
            points = [
                (random.randint(0, size), random.randint(0, size)) 
                for _ in range(num_points)
            ]
            draw.polygon(points, fill=shape_color)
            
        elif shape_type == "line":
            start = (random.randint(0, size), random.randint(0, size))
            end = (random.randint(0, size), random.randint(0, size))
            width = random.randint(1, 3)
            draw.line([start, end], fill=shape_color, width=width)

    # 3. Add soft blurring to simulate organic canvas diffusion
    image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.2)))
    
    # Convert back to standard RGB (drops the transparency alpha channel for PyTorch)
    return image.convert("RGB")


class AbstractArtDataset(Dataset):
    """
    A custom PyTorch Dataset that generates abstract expressionist paintings
    on the fly. Enables infinite data sampling without needing disk storage.
    """
    def __init__(self, size=64, dataset_length=5000):
        self.size = size
        self.length = dataset_length
        
        # PyTorch Transformations:
        # 1. ToTensor converts the PIL Image [0, 255] to a PyTorch float tensor [0.0, 1.0]
        # 2. Normalize transforms the values to the [-1, 1] range: image = (image - mean) / std
        #    Formula: (x - 0.5) / 0.5 = 2x - 1, mapping [0, 1] to [-1, 1]
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])

    def __len__(self):
        # Return a virtual epoch length
        return self.length

    def __getitem__(self, idx):
        # Generate abstract artwork PIL image
        pil_img = draw_abstract_canvas(self.size)
        
        # Apply transformation to get the normalized tensor
        tensor_img = self.transform(pil_img)
        
        return tensor_img


# Test utility: Save a sample sheet when dataset.py is run directly
if __name__ == "__main__":
    print("Testing abstract art dataset generator...")
    dataset = AbstractArtDataset(size=64, dataset_length=5)
    print(f"Dataset length: {len(dataset)}")
    
    # Fetch first item
    sample = dataset[0]
    print(f"Sample shape (C, H, W): {sample.shape}")
    print(f"Min pixel value: {sample.min().item():.3f}, Max pixel value: {sample.max().item():.3f}")
    
    # Convert back to PIL to save and preview
    # De-normalize: x = (x * 0.5) + 0.5
    denorm = sample * 0.5 + 0.5
    to_pil = transforms.ToPILImage()
    img = to_pil(denorm)
    img.save("dataset_sample.png")
    print("Saved a test painting to dataset_sample.png!")
