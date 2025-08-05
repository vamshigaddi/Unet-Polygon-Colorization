import os
import json
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T

# Add magenta and correct color names
COLOR_MAP = {
    "red": (255, 0, 0),
    "green": (0, 255, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "purple": (128, 0, 128),
    "orange": (255, 165, 0),
    "cyan": (0, 255, 255),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "magenta": (255, 0, 255)
}

class PolygonColorDataset(Dataset):
    def __init__(self, root_dir, transform=None, image_size=128):
        self.root_dir = root_dir
        self.data_path = os.path.join(root_dir, 'data.json')
        with open(self.data_path, 'r') as f:
            self.samples = json.load(f)

        self.transform = transform or T.Compose([
            T.Resize((image_size, image_size)),
            T.ToTensor()
        ])
        self.image_size = image_size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Updated key names
        input_path = os.path.join(self.root_dir, 'inputs', sample['input_polygon'])
        output_path = os.path.join(self.root_dir, 'outputs', sample['output_image'])

        input_img = Image.open(input_path).convert('RGB')
        output_img = Image.open(output_path).convert('RGB')

        colour_name = sample['colour'].lower()
        color_rgb = COLOR_MAP.get(colour_name, (0, 0, 0))  # fallback to black
        color_tensor = T.ToTensor()(Image.new("RGB", (self.image_size, self.image_size), color_rgb))

        input_tensor = self.transform(input_img)
        output_tensor = self.transform(output_img)

        return {
            "input_image": input_tensor,      # shape [3, H, W]
            "color_tensor": color_tensor,     # shape [3, H, W]
            "target_image": output_tensor     # shape [3, H, W]
        }
