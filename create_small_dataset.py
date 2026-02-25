import os
import shutil
import random

# Change this path if needed
source_path = "dataset/chest_xray/train"
target_path = "dataset_small/train"

classes = ["NORMAL", "PNEUMONIA"]

num_images = 400  # change to 300 if you want smaller

for cls in classes:
    os.makedirs(os.path.join(target_path, cls), exist_ok=True)
    
    images = os.listdir(os.path.join(source_path, cls))
    selected_images = random.sample(images, num_images)
    
    for img in selected_images:
        shutil.copy(
            os.path.join(source_path, cls, img),
            os.path.join(target_path, cls, img)
        )

print("✅ Small dataset created successfully!")