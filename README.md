# A-Parallax-Aware-Attention-Driven-Deep-Image-Stitching-Method-for-Aerial-Drone-Applications.
# 🚀 Parallax-Aware Attention-Driven Deep Image Stitching for Aerial Drone Applications

## 📌 Overview

This project presents a hybrid image stitching framework combining **classical computer vision** and **deep learning (attention-based)** techniques.
It is designed to handle **parallax distortion** in aerial drone images and produce high-quality panoramic outputs.

---

## 🖼️ Sample Outputs

### 🔹 Deep Learning Stitching Results

![Output 1](stitched_output.jpg)
![Output 2](stitched_output1.jpg)
![Output 3](stitched_output2.jpg)

---

## 🧠 Model Architecture

* Encoder for feature extraction
* Spatial Attention module
* Feature fusion
* Decoder for final stitched output

The model enhances important regions using attention and combines features from both images.

---

## ⚙️ Technologies Used

* Python
* PyTorch
* OpenCV
* NumPy
* Scikit-image

---

## 📂 Project Structure

```
models/
  ├── encoder.py
  ├── attention.py
  ├── stitching_net.py

utils/
  ├── dataloader.py
  ├── homography.py
  ├── metrics.py
  ├── reprojection_error.py

classical_stitch.py
train.py
test.py
```

---

## 🔍 Key Features

✔️ Handles parallax distortion
✔️ Attention-based feature fusion
✔️ Hybrid approach (DL + Classical CV)
✔️ Evaluation using SSIM, PSNR, Reprojection Error
✔️ Fast processing (~237 ms per pair)

---

## 🔬 Classical vs Deep Learning Comparison

| Method                       | Advantages                         | Limitations               |
| ---------------------------- | ---------------------------------- | ------------------------- |
| Classical (ORB + Homography) | Fast, simple                       | Poor handling of parallax |
| Deep Learning (Proposed)     | Better alignment, smoother results | Slightly slower           |

### 📌 Observation

* Classical method shows visible seams and distortions
* Deep learning method produces smoother and more accurate stitching

---

## 📊 Results

| Metric             | Value    | Interpretation       |
| ------------------ | -------- | -------------------- |
| SSIM               | 0.9578   | Excellent similarity |
| PSNR               | 30.42 dB | High-quality output  |
| Reprojection Error | 0.707 px | Sub-pixel accuracy   |
| Time               | 237 ms   | Fast processing      |

### 🔍 Observations

* All image pairs achieved **excellent stitching quality**
* Minimal visible seams and distortions
* Strong alignment even in parallax conditions

---

## ▶️ How to Run

### 1️⃣ Install dependencies

```bash
pip install torch opencv-python numpy scikit-image
```

### 2️⃣ Train model

```bash
python train.py
```

### 3️⃣ Test stitching

```bash
python test.py
```

### 4️⃣ Run classical method

```bash
python classical_stitch.py
```

---

## 📊 Evaluation Metrics

* **SSIM (Structural Similarity Index)**
* **PSNR (Peak Signal-to-Noise Ratio)**
* **Reprojection Error**

---

## ⚠️ Limitations

* Minor distortions due to parallax
* Visible seams in highly complex scenes
* Black regions after warping (cropped in post-processing)

---

## 🔮 Future Improvements

* GAN-based stitching refinement
* Multi-image panorama stitching
* Real-time optimization
* Advanced seam blending

---

## 👩‍💻 Author

**Kashish Tiwari**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!
