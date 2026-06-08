# NeuroSketch: Generative Art Explorer (WGAN-GP)

This repository contains a PyTorch implementation of a **Wasserstein Generative Adversarial Network with Gradient Penalty (WGAN-GP)**. The model trains on a procedurally generated dataset of abstract canvases and learns to synthesize original abstract expressionist paintings. 

Also included is an interactive **Streamlit web application** that lets you explore the model's 100-dimensional latent space and morph art canvases dynamically in real-time.

---

## 📚 Mathematical Foundation (WGAN-GP)

Traditional GANs (such as DCGAN) minimize Jensen-Shannon Divergence. If the discriminator learns too quickly, the generator's gradients vanish, stalling training. WGAN resolves this by optimizing the **Wasserstein Distance** (also known as the Earth Mover's Distance), which measures the minimum work required to morph one probability distribution into another.

### 1. The Wasserstein Loss
Using the Kantorovich-Rubinstein duality, the objective function is defined as:

$$\min_{G} \max_{D \in \mathcal{D}} \mathbb{E}_{x \sim \mathbb{P}_r}[D(x)] - \mathbb{E}_{\tilde{x} \sim \mathbb{P}_g}[D(\tilde{x})]$$

where $\mathbb{P}_r$ is the real data distribution, $\mathbb{P}_g$ is the generated data distribution (where $\tilde{x} = G(z)$), and $\mathcal{D}$ is the set of 1-Lipschitz continuous functions.

### 2. Gradient Penalty (GP)
To enforce 1-Lipschitz continuity, we penalize the Critic if the norm of its gradients deviates from 1. We sample random interpolates $\hat{x}$ between real and fake images:

$$\hat{x} = \epsilon x + (1 - \epsilon) \tilde{x} \quad \text{for } \epsilon \sim U(0,1)$$

The gradient penalty term added to the Critic's loss is:

$$GP = \lambda \mathbb{E}_{\hat{x}} \left[ \left( \Vert \nabla_{\hat{x}} D(\hat{x}) \Vert_2 - 1 \right)^2 \right]$$

In practice, we set the regularization strength $\lambda = 10$.

---

## 🗂️ Project Directory Structure

* **`dataset.py`**: A custom PyTorch `Dataset` that procedurally draws abstract elements (bezier splines, transparent ellipses, overlapping polygons, and blurs) using the `Pillow` graphics canvas. It scales and normalizes pixel values to the $[-1, 1]$ range.
* **`model.py`**: The neural architectures.
  - **Generator**: Uses Transposed Convolutions (`ConvTranspose2d`) to scale a 100-D vector into a $3 \times 64 \times 64$ image. Employs `BatchNorm2d` and `ReLU`.
  - **Critic**: Uses 2D Convolutions (`Conv2d`) to downsample images to a scalar score. Employs `GroupNorm` (configured as LayerNorm) and `LeakyReLU`. *Batch Normalization is avoided in the Critic because it couples samples in a batch, breaking the Lipschitz gradient penalty constraint.*
* **`train.py`**: The training pipeline. Updates the Critic 5 times for every 1 update to the Generator, computes the Gradient Penalty, and saves checkpoint files to `models/` and visual logs to `outputs/`.
* **`app.py`**: A Streamlit dashboard that loads the trained generator and lets you slide between two latent vectors to morph images.

---

## 🚀 How to Run the Project

### 1. Install Dependencies
Make sure you have Python installed, then run:
```bash
pip install -r requirements.txt
```

### 2. Run Training
Train the WGAN-GP model. By default, it runs for 15 epochs and outputs progress grids to the `outputs/` folder.
```bash
python train.py --epochs 15 --batch-size 64
```
*Note: If a CUDA-enabled GPU is available, the script will automatically use it; otherwise, it will default to the CPU.*

### 3. Launch the Web Application
Run the Streamlit application to explore the latent space using a graphical UI:
```bash
streamlit run app.py
```
*Note: The app will run using untrained random weights if it doesn't find `models/generator.pth`, allowing you to inspect the UI layout immediately.*
