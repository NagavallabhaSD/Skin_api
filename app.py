import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from torchvision import transforms
from transformers import BertTokenizer, BertModel
import io
import os

# --------------------
# Device (Render = CPU)
# --------------------
device = torch.device("cpu")

# --------------------
# Load model checkpoint
# --------------------
MODEL_PATH = "multimodal_skin_model.pth"

if not os.path.exists(MODEL_PATH):
    raise RuntimeError("Model file not found: multimodal_skin_model.pth")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device,
    weights_only=False
)

labels = checkpoint["labels"]

# --------------------
# Model definitions
# --------------------
class ImageCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )

    def forward(self, x):
        return self.net(x).flatten(1)

class MultiModalModel(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.image_encoder = ImageCNN()
        self.text_encoder = BertModel.from_pretrained("bert-base-uncased")

        # Freeze BERT
        for p in self.text_encoder.parameters():
            p.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(64 + 768, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, n_classes)
        )

    def forward(self, image, input_ids, attention_mask):
        img_f = self.image_encoder(image)
        txt_f = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).pooler_output
        return self.classifier(torch.cat([img_f, txt_f], dim=1))

# --------------------
# Initialize model
# --------------------
model = MultiModalModel(len(labels))
model.load_state_dict(checkpoint["model_state"])
model.to(device)
model.eval()

print("✅ Model loaded successfully")

# --------------------
# Preprocessing
# --------------------
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

img_tfms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# --------------------
# FastAPI app
# --------------------
app = FastAPI(title="Skin Disease Detection API")

# --------------------
# Health check
# --------------------
@app.get("/health")
def health():
    return {"status": "ok"}

# --------------------
# Prediction endpoint
# --------------------
@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    text: str = Form("")
):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file")

    image = img_tfms(image).unsqueeze(0)

    enc = tokenizer(
        text if text.strip() else "No clinical information provided.",
        padding="max_length",
        truncation=True,
        max_length=64,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = model(
            image,
            enc["input_ids"],
            enc["attention_mask"]
        )
        probs = F.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, dim=1)

    return JSONResponse({
        "predicted_class": labels[pred.item()],
        "confidence": round(conf.item(), 4)
    })
