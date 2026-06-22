import os 
import sys 
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

import torch 
import torch.nn.functional as F
import gradio as gr 
import numpy as np 

from PIL import Image 

from torchvision import transforms 
from torchvision.utils import make_grid 

from config import cfg 
from models.vae import VAE 

device = 'cpu'
vae = VAE(latent_dim=cfg.latent_dim).to(device)
vae.load_state_dict(torch.load(
    os.path.join(cfg.checkpoint_dir,"vae_final.pt"),
    map_location=device
))
vae.eval()

directions = torch.load(os.path.join(cfg.checkpoint_dir,"attribute_directions.pt"),
                        map_location=device)

# transform 
transform = transforms.Compose([
    transforms.CenterCrop(128),
    transforms.Resize((cfg.image_size,cfg.image_size)),
    transforms.ToTensor(),
])

# helpers 
def tensor_to_image(x):
    x = torch.sigmoid(x)
    x = x.squeeze(0)
    x = x.clamp(0,1)
    x = x.permute(1,2,0)
    x = x.detach().cpu().numpy()
    x = (255*x).astype(np.uint8)
    img = Image.fromarray(x)
    img = img.resize((512,512),Image.Resampling.LANCZOS)
    return img

@torch.no_grad()
def encode_image(image):
    image = transform(image)
    image = image.unsqueeze(0)
    image = image.to(device)
    mu, _ = vae.encoder(image)
    return mu 

@torch.no_grad()
def decode_latent(z):
    logits = vae.decoder(z)
    return tensor_to_image(logits)

# attribute edidint 
@torch.no_grad()
def edit_face(image, smile, gender, young, glasses,direction):
    z = encode_image(image)
    z = (
        z 
        + smile * directions[f'Smiling_{direction}'].to(device) 
        + gender * directions[f'Male_{direction}'].to(device)
        + young * directions[f'Young_{direction}'].to(device)\
        + glasses * directions[f'Eyeglasses_{direction}'].to(device) 
         
        ) 
    return decode_latent(z)

# random face 
@torch.no_grad()
def random_face():
    z = torch.randn(1,cfg.latent_dim,device=device)
    return decode_latent(z)

# latent grid
@torch.no_grad()
def latent_grid(dim1,dim2):
    dim1 = int(dim1)
    dim2 = int(dim2)

    values = np.linspace(-3,3,5)
    images = []
    for y in values:
        row = []
        for x in values:
            z = torch.zeros(1,cfg.latent_dim,
            device=device)
            z[0,dim1] = x 
            z[0, dim2] = y 
            logits = vae.decoder(z)
            img = torch.sigmoid(logits)
            row.append(img.squeeze(0))
        images.extend(row)
    grid = make_grid(images,nrow=5)

    grid = (grid.permute(1,2,0).cpu().numpy())
    grid = (grid * 255).astype(np.uint8)
    return Image.fromarray(grid)

@torch.no_grad()
def reconstruct(image):
    mu  = encode_image(image)

    logits = vae.decoder(mu)

    return tensor_to_image(logits)

@torch.no_grad()
def latent_grid_from_image(image_tensor, dim1, dim2):
    dim1 = int(dim1)
    dim2 = int(dim2)

    values = np.linspace(-3, 3, 5)

    # encode image
    mu = encode_image(image_tensor)

    # use mean latent
    z_base = mu

    images = []

    for y in values:
        row = []

        for x in values:
            z = z_base.clone()

            z[:, dim1] += x
            z[:, dim2] += y

            logits = vae.decoder(z)
            img = torch.sigmoid(logits)

            row.append(img.squeeze(0))

        images.extend(row)

    grid = make_grid(images, nrow=5)
    grid = F.interpolate(
        grid.unsqueeze(0),
        size=(1024, 1024),
        mode="bilinear",
        align_corners=False
    ).squeeze(0)

    grid = grid.permute(1, 2, 0).cpu().numpy()
    grid = (grid * 255).astype(np.uint8)

    return Image.fromarray(grid)

@torch.no_grad()
def run_interpolation(img_a,img_b,steps):
    mu_a = encode_image(img_a)
    mu_b = encode_image(img_b)
    frames = []
    for t in torch.linspace(0,1,int(steps)):
        z = torch.lerp(mu_a,mu_b,t.item())
        frames.append(decode_latent(z))
    return frames

@torch.no_grad()
def run_arithmetic(img_a,img_b,img_c):
    mu_a = encode_image(img_a)
    mu_b = encode_image(img_b)
    mu_c = encode_image(img_c)
    z = mu_a + (mu_b - mu_c)
    return decode_latent(z)

# -------------------------

# UI

# -------------------------

with gr.Blocks() as demo:
    gr.Markdown("# CelebA Latent Explorer")
    with gr.Tab(
        "Attribute Editing"
    ):
        input_image = gr.Image(type='pil')
        smile_slider = gr.Slider(-5,5,value=0,label="Smile")
        gender_slider = gr.Slider(-5,5,value=0,label='Gender')
        young_slider = gr.Slider(-5,5,value=0,label='Young')
        glasses_slider = gr.Slider(-5,5,value=0,label='Eyeglasses')
        direction_method = gr.Dropdown(choices=['mean','logistic','svm'],value='svm',label='Direction Method')
        edit_button = gr.Button("Generate")

        edited_output = gr.Image(type="pil",height=512)
        edit_button.click(
            edit_face,
            inputs=[
                input_image,
                smile_slider,
                gender_slider,
                young_slider,
                glasses_slider,
                direction_method
            ],
            outputs = edited_output
        )
    
    with gr.Tab("Random Face"):
        generate_btn = gr.Button("Generate Random Face")
        random_output = gr.Image(type="pil",height=512)
        generate_btn.click(random_face,outputs=random_output)

    with gr.Tab("Reconstruct Face"):
        input_image1 = gr.Image(type='pil')
        recon_btn = gr.Button("Reconstruct Face")
        recon_output = gr.Image(type="pil",height=512)
        recon_btn.click(reconstruct,inputs=[input_image1],outputs=recon_output)


    with gr.Tab("Latent Grid"):
        dim1 = gr.Slider(0,
                         cfg.latent_dim - 1,
                         value=0,
                         step = 1,
                         label = 'Latent Dimension 1')
        dim2 = gr.Slider(
            0, cfg.latent_dim - 1,
            value = 1, 
            step = 1,
            label = 'Latent Dimension 2'
        )

        grid_btn = gr.Button("Generate Grid")
        grid_output = gr.Image(type="pil",height=512)
        grid_btn.click(
            latent_grid,
            inputs=[dim1,dim2],
            outputs = grid_output
        )
    with gr.Tab("Interpolate"):
        with gr.Row():
            img_a = gr.Image(label="Face A",type="pil")
            img_b = gr.Image(label="Face B",type="pil")
        steps = gr.Slider(5,16,value=8,step=1,label='Steps')
        interp_btn = gr.Button("Walk the latent space")
        out = gr.Gallery(label="Interpolation",columns=8)
        interp_btn.click(run_interpolation,[img_a,img_b,steps],out)

    with gr.Tab("Latent Arithmetic"):
        with gr.Row():
            img1 = gr.Image(label="Face A",type="pil")
            img2 = gr.Image(label="Face B",type="pil")
            img3 = gr.Image(label="Face C",type="pil")
        ari_btn = gr.Button("Let's do Arithmetic")
        ari_out = gr.Image(type="pil",height=512)
        ari_btn.click(run_arithmetic,[img1,img2,img3],ari_out)

demo.launch()