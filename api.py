from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
from torchvision import models, transforms
import io

app = FastAPI()

# 1. CONFIGURATION
# These must match exactly what you used during training
CLASSES = ['covid19', 'normal', 'pneumonia', 'tubercuosis']
MODEL_PATH = "medical_resnet_4class.pth"

# 2. LOAD MODEL (The "Brain")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Loading model onto {device}...")

try:
    # Recreate the exact architecture
    model = models.resnet50(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, len(CLASSES))
    
    # Load the weights you trained
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    model = model.to(device)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Make sure 'medical_resnet_4class.pth' is in the same folder!")

# 3. PRE-PROCESSING (Standardize images)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 4. API ENDPOINTS
@app.get("/")
def home():
    return {"message": "SmartScan Medical API is Running. Go to /docs to test."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # A. Read the uploaded image
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
    except Exception:
        return {"error": "Invalid image file"}
    
    # B. Preprocess
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # C. Inference
    with torch.no_grad():
        output = model(input_tensor)
        probs = torch.nn.functional.softmax(output, dim=1)
        score, index = torch.max(probs, 1)
        
    # D. Return JSON
    return {
        "diagnosis": CLASSES[index.item()],
        "confidence": float(score.item()),
        "status": "success"
    }

if __name__ == "__main__":
    import uvicorn
    # Host 0.0.0.0 makes it accessible to your phone later
    uvicorn.run(app, host="0.0.0.0", port=8000)