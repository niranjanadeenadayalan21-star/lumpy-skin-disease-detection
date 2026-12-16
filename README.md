# 🐄 Lumpy Skin Disease Detection in Cattle using Deep Learning

**MSc Data Science dissertation, University of Greenwich (2025)**
*Computer Vision–Based Detection of Livestock Skin Diseases Using Advanced Deep Neural Networks*

This project uses deep learning to classify cattle skin images as **Lumpy Skin** (affected by Lumpy Skin Disease) or **Normal Skin**. It compares three image classification models and includes a simple Flask web app where a user can upload a cow image and get a prediction.

---

## 📌 Problem

Lumpy Skin Disease (LSD) is a viral disease that affects cattle health and agricultural productivity. Early detection is essential for treatment and for controlling outbreaks, but manual visual inspection is slow and depends on expert knowledge.

The aim of this project was to build and evaluate an automated, image-based system to support early detection of LSD, one that could be practical for farmers and veterinarians.

---

## 📊 Dataset

- **Source:** Roboflow (cattle skin image dataset curated for Lumpy Skin Disease detection)
- **Size:** 1,732 labelled cattle images
- **Classes:** Lumpy Skin, Normal Skin (mild imbalance in favour of Normal Skin)
- **Split:** approximately 70% training, 20% validation, 10% test

**Preprocessing:** resizing to 224 × 224, normalisation, automatic orientation correction, and data augmentation (training set only).

> The dataset is not included in this repository.

---

## 🧠 Models Compared

| Model | Description |
|---|---|
| **Custom CNN** | A purpose-built convolutional network, used as a baseline |
| **ResNet18** | Transfer learning from ImageNet pre-trained weights |
| **YOLOv8-cls** | Ultralytics YOLOv8 in classification mode |

All models were trained and evaluated under consistent conditions, using accuracy, precision, recall, F1-score and confusion matrices. Particular attention was paid to **recall for the Lumpy Skin class**, because missed cases of disease are the most costly error.

---

## 🏆 Results

| Model | Accuracy | Lumpy Skin Precision | Lumpy Skin Recall | Lumpy Skin F1 |
|---|---|---|---|---|
| Custom CNN | 85% | 0.79 | 0.66 | 0.72 |
| ResNet18 | 54% | 0.28 | 0.38 | 0.32 |
| **YOLOv8-cls** | **93%** | **0.89** | **0.86** | **0.88** |

**YOLOv8 achieved the best performance** across all metrics, with fast inference suitable for real-time use.

### YOLOv8 confusion matrix (normalised)
![YOLOv8 confusion matrix](images/yolov8_confusion_matrix.png)

### YOLOv8 classification report
![YOLOv8 classification report](images/yolov8_classification_report.png)

---

## 💡 Key Findings

1. **YOLOv8 is well suited to this task.** It gave the highest accuracy and the best recall for diseased cattle.
2. **Transfer learning is not always the best choice.** ResNet18 performed poorly, most likely because of the small dataset and the difference between ImageNet images and cattle skin textures.
3. **Data quality matters.** Preprocessing choices and class imbalance had a significant effect on results, particularly for the transfer learning model.

---

## 💻 Web App Demo

The repository includes a Flask web app that lets a user upload a cattle image and see the predicted class.

- `train.py` trains an image classifier (ResNet18) on images organised in `data/train` and `data/val` folders, and saves it to `model/model.pth`.
- `app.py` loads the saved model and serves the web interface (`templates/index.html` and `templates/result.html`).

### How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your images in this structure:
#    data/train/<class_name>/*.jpg
#    data/val/<class_name>/*.jpg

# 3. Train the model
python train.py

# 4. Start the web app
python app.py
```

While `app.py` is running, open `http://127.0.0.1:5000` in your browser. This is a local address, so it only works on the computer where the app is running.

---

## 📁 Project Structure

```
lumpy-skin-disease-detection/
├── app.py                  # Flask web app
├── train.py                # Model training script
├── requirements.txt
├── templates/
│   ├── index.html          # Upload page
│   └── result.html         # Prediction result page
├── static/uploads/         # Uploaded images (created at runtime)
├── model/                  # Saved model (not included)
└── images/                 # Result charts for this README
```

---

## 🔮 Future Work

- Experiment with additional model architectures
- Deploy the best-performing model (YOLOv8) as a mobile or web app for real-time field diagnosis
- Validate the system in the field with veterinarians and farmers

---

## 🛠️ Tools & Technologies

Python · PyTorch · Torchvision · Ultralytics YOLOv8 · Flask · Pillow · Bootstrap

---

## 👩‍💻 Author

**Niranjana Deenadayalan**, Data Analyst, London
[GitHub](https://github.com/niranjanadeenadayalan21-star) · [LinkedIn](https://www.linkedin.com/in/niranjanadeenadayalan)
