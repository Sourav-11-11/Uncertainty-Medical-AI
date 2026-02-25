import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import numpy as np
import os

# -----------------------------
# Load Model
# -----------------------------
from torch import nn

# Create same structure as training
class PneumoniaModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(self.model.fc.in_features, 2)
        )

    def forward(self, x):
        return self.model(x)

model = PneumoniaModel()
model.load_state_dict(torch.load("model.pth", map_location=torch.device("cpu")))
model.train()   # IMPORTANT for Monte Carlo Dropout

# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

classes = ["NORMAL", "PNEUMONIA"]

# -----------------------------
# Monte Carlo Dropout Prediction
# -----------------------------
def predict_with_uncertainty(image, n_samples=20):
    image = image.unsqueeze(0)
    predictions = []

    for _ in range(n_samples):
        output = model(image)
        prob = F.softmax(output, dim=1)
        predictions.append(prob.detach().numpy())

    predictions = np.array(predictions)
    mean_prediction = predictions.mean(axis=0)
    uncertainty = predictions.std(axis=0)

    return mean_prediction[0], uncertainty[0]

# -----------------------------
# Manual Input
# -----------------------------
image_path = input("\nEnter image path (example: test_image.jpeg): ")

if not os.path.exists(image_path):
    print("❌ Image not found. Please check the path.")
    exit()

image = Image.open(image_path).convert("RGB")
image = transform(image)

mean_pred, uncertainty = predict_with_uncertainty(image)

predicted_class = classes[np.argmax(mean_pred)]
confidence = np.max(mean_pred)
uncertainty_score = np.mean(uncertainty)

# -----------------------------
# Clean Output
# -----------------------------
print("\n" + "="*50)
print("🩺 AI Medical Diagnosis Result")
print("="*50)
print(f"📷 Image Tested      : {image_path}")
print(f"🧠 Prediction        : {predicted_class}")
print(f"📊 Confidence Score  : {confidence:.4f}")
print(f"📉 Uncertainty Score : {uncertainty_score:.4f}")

if uncertainty_score > 0.15:
    print("⚠ Recommendation     : Doctor Review Required")
else:
    print("✅ Recommendation     : Prediction is Reliable")

print("="*50)