from flask import Flask, render_template, request
import torch
from torchvision import transforms, models
from PIL import Image
from werkzeug.utils import secure_filename
import os

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
MODEL_PATH = "model/model.pth"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load model
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    classes = checkpoint["classes"]

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model, classes

model, classes = load_model()

# Preprocess uploaded image
def preprocess(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)

# Home Page
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["image"]

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        img_tensor = preprocess(filepath)

        with torch.no_grad():
            preds = model(img_tensor)
            _, label = torch.max(preds, 1)
            result = classes[label.item()]

        return render_template("result.html", image=filename, prediction=result)

    return render_template("index.html")

if __name__ == "__main__":
    app.run(debug=True)