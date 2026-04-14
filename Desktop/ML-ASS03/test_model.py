import torch
from transformers import pipeline
from PIL import Image
import requests

# 1. Initialize the pipeline with the ViT model
# This will download the model to your local cache (~350MB)
model_id = "google/vit-base-patch16-224"
classifier = pipeline("image-classification", model=model_id)

# 2. Load an image (Local file or URL)
url = "http://images.cocodataset.org/val2017/000000039769.jpg" # Example: cats
image = Image.open(requests.get(url, stream=True).raw)

# 3. Run Inference
results = classifier(image)

# 4. Print results professionally
print(f"Results for {model_id}:")
for result in results:
    print(f" - {result['label']}: {round(result['score'], 4)}")