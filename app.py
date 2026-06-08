import streamlit as st
import torch
import numpy as np
from PIL import Image
import os

from model import Generator

# Helper to convert PyTorch tensor [-1, 1] to a displayable NumPy image [0, 255]
def tensor_to_numpy_image(tensor):
    # Remove batch dimension if present
    if len(tensor.shape) == 4:
        tensor = tensor.squeeze(0)
    
    # 1. De-normalize from [-1, 1] to [0, 1]
    img = tensor.detach().cpu().clone()
    img = img * 0.5 + 0.5
    img = torch.clamp(img, 0.0, 1.0)
    
    # 2. Reshape from PyTorch (Channels, Height, Width) to standard image (Height, Width, Channels)
    img_np = img.numpy()
    img_np = np.transpose(img_np, (1, 2, 0))
    
    # 3. Scale to [0, 255] and convert to integer pixels
    img_np = (img_np * 255).astype(np.uint8)
    return img_np


# Cache the model loader so it doesn't reload the file on every slider interaction
@st.cache_resource
def load_generator_model():
    model = Generator(latent_dim=100)
    weights_path = "models/generator.pth"
    
    if os.path.exists(weights_path):
        # Load trained weights
        state_dict = torch.load(weights_path, map_location=torch.device('cpu'))
        model.load_state_dict(state_dict)
        model.eval()
        is_trained = True
    else:
        # Fallback to randomly initialized weights so the UI still works immediately
        model.eval()
        is_trained = False
        
    return model, is_trained


# Initialize Streamlit Page Config
st.set_page_config(
    page_title="NeuroSketch WGAN-GP Explorer",
    page_icon="🎨",
    layout="wide"
)

# App Header
st.title("🎨 NeuroSketch: GAN Latent Space Explorer")
st.markdown("""
Welcome to the interactive explorer for **NeuroSketch**, a **Wasserstein GAN with Gradient Penalty (WGAN-GP)**.
This model learns the underlying geometric distributions of abstract paintings and generates completely original canvases from random vectors.
""")

# Load Generator
gen, is_trained = load_generator_model()

if not is_trained:
    st.warning("⚠️ **Running with untrained weights.** The weights file `models/generator.pth` was not found. The app will generate random noise-like art until you run `python train.py` to train the model.")
else:
    st.success("✅ **Successfully loaded trained generator weights!**")

# Setup Persistent Session State for Latent Vectors
# We need to save the vectors across slider redraws
if 'z_A' not in st.session_state:
    st.session_state.z_A = torch.randn(1, 100)
if 'z_B' not in st.session_state:
    st.session_state.z_B = torch.randn(1, 100)

# Layout Columns
col_ctrl, col_display = st.columns([1, 1])

with col_ctrl:
    st.header("🎛️ Latent Space Controls")
    st.markdown("""
    In generative models, the **latent space** is a compressed vector space where similar vectors represent images with similar features. 
    By interpolating between two points, we can morph one painting into another.
    """)
    
    # Buttons to resample latent vectors A and B
    if st.button("🎲 Resample Art Canvas A"):
        st.session_state.z_A = torch.randn(1, 100)
        
    if st.button("🎲 Resample Art Canvas B"):
        st.session_state.z_B = torch.randn(1, 100)
        
    # Interpolation Slider (Alpha parameter)
    alpha = st.slider(
        "🎚️ Morph slider (Art A ──> Art B)",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
        help="Adjust to blend the characteristics of Canvas A and Canvas B."
    )
    
    # Mathematical explanation
    st.markdown("### 🧮 Latent Interpolation Formula (LERP)")
    st.latex(r"z_{interpolated} = (1 - \alpha) \cdot z_A + \alpha \cdot z_B")
    st.markdown("""
    As you adjust the slider ($\alpha$), we calculate a weighted average of vectors $z_A$ and $z_B$, and pass it through the Generator:
    """)
    st.latex(r"Image = G(z_{interpolated})")

with col_display:
    st.header("🖼️ Neural Canvas Output")
    
    # Perform LERP interpolation
    z_interp = (1.0 - alpha) * st.session_state.z_A + alpha * st.session_state.z_B
    
    # Generate image
    with torch.no_grad():
        generated_tensor = gen(z_interp)
        numpy_img = tensor_to_numpy_image(generated_tensor)
        
    # Scale up image for better viewing in UI
    display_size = (350, 350)
    pil_img = Image.fromarray(numpy_img).resize(display_size, Image.Resampling.NEAREST)
    
    # Center and display the generated image
    st.image(
        pil_img, 
        caption=f"Morphed Painting (Alpha: {alpha:.2f})", 
        use_column_width=False
    )

st.markdown("---")

# Analytics and Details Section
col_theory, col_losses = st.columns([1.2, 0.8])

with col_theory:
    st.subheader("📚 WGAN-GP Architecture Details")
    st.markdown("""
    Unlike standard GANs which treat classification as predicting a probability (real/fake), this network is a **Wasserstein GAN**. 
    
    - **No bounded outputs**: The Critic outputs a raw score measuring the "earth mover's distance" (Wasserstein distance) between distributions.
    - **Stability**: The gradient penalty prevents vanishing gradients, making it theoretically stable to train the Critic to optimality.
    - **Generator**: Uses Transposed Convolutions, Batch Normalization, and ReLU activations.
    - **Critic**: Uses 2D Convolutions, Layer Normalization, and LeakyReLU activations.
    """)

with col_losses:
    st.subheader("📈 Training Loss Metrics")
    curves_path = "outputs/loss_curves.png"
    if os.path.exists(curves_path):
        st.image(curves_path, caption="WGAN-GP Loss curves across epochs")
    else:
        st.info("ℹ️ Loss curves will be displayed here once you run the training script `python train.py`.")
