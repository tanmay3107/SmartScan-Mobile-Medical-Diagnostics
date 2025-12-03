from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
from torchvision import models, transforms
import io

app = FastAPI()

# 1. LOAD MODEL
CLASSES = ['covid19', 'normal', 'pneumonia', 'tubercuosis']
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.resnet50(pretrained=False)
model.fc = torch.nn.Linear(model.fc.in_features, 4)
# Load weights (Ensure the path is correct)
model.load_state_dict(torch.load("medical_resnet_4class.pth", map_location=device))
model.eval()
model = model.to(device)

# 2. PRE-PROCESSING
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@app.get("/")
def home():
    return {"message": "SmartScan Medical API is Running!"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Read Image
    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    
    # Preprocess
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # Inference
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.nn.functional.softmax(output, dim=1)
        score, index = torch.max(probs, 1)
        
    return {
        "diagnosis": CLASSES[index.item()],
        "confidence": float(score.item()),
        "status": "success"
    }

# To run: uvicorn api:app --reload