# CASTING_DEFECT_DETECTION
# 🔍 CASTING DEFECT DETECTION USING CNNs

This project leverages Convolutional Neural Networks (CNNs) for automated detection of casting defects in submersible pump impeller components. The system uses a MobileNetV2 model trained on grayscale images to classify them into **Defective** and **Non-Defective (OK)** categories.

---

## 📁 Dataset Details

- **Total Images:** 7348
- **Image Size:** 300x300 pixels (resized to 256x256 for training)
- **Color:** Grayscale (converted to 3-channel RGB for compatibility with MobileNetV2)
- **Classes:**
  - `0` → Defective
  - `1` → OK (Non-Defective)
- **Augmentation:** Already applied

---

## 🧠 Model Architecture

- **Base Model:** MobileNetV2 (pre-trained on ImageNet, `include_top=False`)
- **Added Layers:**
  - `Flatten`
  - `Dense(256, activation='relu')`
  - `Dropout(0.2)`
  - `Dense(1, activation='sigmoid')` for binary classification

- **Loss Function:** Binary Crossentropy  
- **Optimizer:** Adam  
- **Metrics:** Accuracy

---

## 🛠️ Workflow

1. **Data Loading:**
   - Load image paths for each class
   - Label images (0 = Defective, 1 = OK)
   - Combine, shuffle, and split into training and validation sets

2. **Data Preprocessing:**
   - Decode JPEG
   - Resize to (256, 256)
   - Normalize pixel values to [0, 1]

3. **Model Training:**
   - Trained for 10 epochs using TensorFlow's `model.fit()`

4. **Evaluation:**
   - Classification Report (Precision, Recall, F1-Score)
   - Visualize predicted vs actual images with labels

---

## 📈 Performance

| Metric       | Score    |
|--------------|----------|
| Precision    | 100%     |
| Recall       | 100%     |
| Accuracy     | 100%     |
| F1-Score     | 100%     |

📌 *Achieved near-perfect results on validation data.*

---

## 📊 Visualization

Images with prediction and true label are visualized using matplotlib:

- ✅ Correct predictions are shown in **green**
- ❌ Incorrect predictions are shown in **red**

---

## 🧪 Dependencies

```bash
pip install tensorflow
pip install tqdm
pip install matplotlib
pip install pandas
