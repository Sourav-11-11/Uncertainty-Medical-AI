import torch
import numpy as np
import os
import random
from torchvision import transforms
from PIL import Image
from model import UncertaintyResNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = UncertaintyResNet().to(device)
model.load_state_dict(torch.load("model.pth", map_location=device))
model.train()   # keep dropout ON

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

# -------- SELECT RANDOM IMAGE --------
base_path = "dataset_small/train"
classes = ["NORMAL", "PNEUMONIA"]

true_class = random.choice(classes)
image_list = os.listdir(os.path.join(base_path, true_class))
image_name = random.choice(image_list)

image_path = os.path.join(base_path, true_class, image_name)

# -------- UNCERTAINTY FUNCTION --------
def predict_with_uncertainty(image_path, n_samples=10):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0).to(device)

    predictions = []

    for _ in range(n_samples):
        output = model(image)
        prob = torch.softmax(output, dim=1)
        predictions.append(prob.detach().cpu().numpy())

    predictions = np.array(predictions)

    mean_prediction = predictions.mean(axis=0)
    uncertainty = predictions.std(axis=0)

    return mean_prediction, uncertainty


mean_pred, uncertainty = predict_with_uncertainty(image_path)

class_names = ["NORMAL", "PNEUMONIA"]

predicted_class = class_names[np.argmax(mean_pred)]
confidence = float(np.max(mean_pred))
uncertainty_score = float(np.max(uncertainty))

# -------- PROFESSIONAL OUTPUT --------
print("\n" + "="*50)
print("        AI DIAGNOSTIC REPORT")
print("="*50)

print(f"\n📂 Image File       : {image_name}")
print(f"🩺 True Label       : {true_class}")
print(f"🤖 AI Prediction    : {predicted_class}")

print(f"\n📊 Confidence Score : {confidence:.4f}")
print(f"📉 Uncertainty      : {uncertainty_score:.4f}")

if uncertainty_score > 0.1:
    print("\n⚠ STATUS            : HIGH UNCERTAINTY")
    print("👉 Recommendation    : Doctor Review Required")
else:
    print("\n✅ STATUS            : LOW UNCERTAINTY")
    print("👉 Recommendation    : Safe Prediction")

print("\n" + "="*50)