# 🔮 Latent Space Explorer 
Latent Space Explorer is an interactive VAE-powered playground for understanding and manipulating facial representation in latent space.

## 🧬 What You Can Do 
- ✏️ **Attribute Editing** - Control facial features in latent space. Supports (Smile, Gender, Young, Eyeglasses)
- 🎲 **Random Face Generation** - Sample random face from noise. 
- 🔄 **Reconstruction** - Provided face image, it tries to reconstruct image with the VAE 
- 🔲 **Latent Grid** - Explore latent dimensions provided with latent dim1 and latent dim2 and generates 5x5 grid.
- 🌈 **Interpolation** - Morph smoothly between faces.
- ➕ **Latent Arithmetric** - Apply vector algebra to semantic features. 
- 🕹️ **Gradio App** — Interactive interface for all experiments.

## 🧱 How It Works
The VAE model is trained on CelebA dataset to learn the facial representation. Below is the diagram for latent space manipulation.

```mermaid
flowchart TD
    A[Input Image] --> B[Encoder]
    B --> C[Latent Vector]

    C --> D[Attribute Editing]
    C --> E[Random Face]
    C --> F[Interpolation]
    C --> G[Latent Grid]
    C --> H[Latent Arithmetic]
    C --> I[Reconstruction]

    D --> J[Decoder]
    E --> J
    F --> J
    G --> J
    H --> J
    I --> J

    J --> K[Generated Image]
```

## ⚙️ Setup
1. Clone the repo 
2. Install dependencies 
    - pip install -r requirements.txt
3. Run backend 
    - uv run app/app.py 
4. Open the gradio url provided in cli and interact with the app. 