import os 
import torch 
from torch.utils.data import DataLoader 

from config import cfg 
from dataset import CelebADataset
from models.vae import VAE 

from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

import matplotlib.pyplot as plt 
import numpy as np 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model():
    model = VAE(latent_dim=cfg.latent_dim).to(device)
    ckpt = os.path.join(cfg.checkpoint_dir,"vae_final.pt")
    model.load_state_dict(torch.load(
        ckpt, map_location=device
    ))
    model.eval()
    return model 

def get_attribute_index(dataset,attr_name):
    return dataset.attr_names.index(attr_name)

@torch.no_grad()
def compute_direction(model,loader,attr_idx,method="mean"):
    latents, attrs = collect_latents(model,loader)
    labels = (attrs[:, attr_idx] > 0.5).long()
    direction = get_direction(method,latents,labels)
    return direction 

def main_v1():
    dataset = CelebADataset(cfg.data_dir)
    loader = DataLoader(dataset,
                     batch_size=256,shuffle=False,
                     num_workers=cfg.num_workers)
    
    model = load_model()
    directions = {}
    target_attrs = [
        'Smiling',
        'Male',
        'Young',
        'Eyeglasses'
    ]
    for attr_name in target_attrs:
        print(f"Computing {attr_name}")
        
        attr_idx = get_attribute_index(dataset,attr_name)
        direction = compute_direction(model,loader,attr_idx)

        directions[attr_name] = direction 

    save_path = os.path.join(cfg.checkpoint_dir,
                                "attribute_directions.pt")
    
    torch.save(directions,save_path)
    print(f"Saved directions to "
          f"{save_path}")
    

def interpolate(vae,img_a,img_b,steps=10,device='cuda'):
    vae.eval()
    with torch.no_grad():
        mu_a, _ = vae.encoder(img_a.unsqueeze(0).to(device))
        mu_b, _ = vae.encoder(img_b.unsqueeze(0).to(device))
        ts = torch.linspace(0,1,steps, device=device)
        frames = [vae.decoder(torch.lerp(mu_a,mu_b,t)  for t in ts)]
        return torch.cat(frames)

def latent_arithmetic(vae,img_a,img_b,img_c,device='cuda'):
    # result (a + (b-c))
    vae.eval()
    with torch.no_grad():
        mu_a, _ = vae.encoder(img_a.unsqueeze(0).to(device))
        mu_b, _ = vae.encoder(img_b.unsqueeze(0).to(device))
        mu_c, _ = vae.encoder(img_c.unsqueeze(0).to(device))
        z = mu_a + (mu_b - mu_c)
    return vae.decoder(z)

@torch.no_grad()
def collect_latents(model,loader):
    latents = []
    attrs = []
    for images, batch_attrs in loader:
        images = images.to(device)
        mu, _ = model.encoder(images)
        latents.append(mu.cpu())
        attrs.append(batch_attrs)
    latents = torch.cat(latents,dim=0)
    attrs = torch.cat(attrs,dim=0)
    return latents, attrs 

def mean_direction(latents,labels):
    pos = latents[labels==1]
    neg = latents[labels==0]
    direction = pos.mean(0) - neg.mean(0)
    return direction / direction.norm()

def logistic_direction(latents,labels):
    clf = LogisticRegression(max_iter=1000)
    clf.fit(latents.numpy(),
            labels.numpy())
    direction = torch.tensor(
        clf.coef_[0],dtype=torch.float32
    )
    direction = (direction/direction.norm())
    return direction 

def svm_direction(latents,labels):
    svm = LinearSVC(C=1.0,dual=False,max_iter=5000)
    svm.fit(latents.numpy(),
            labels.numpy())
    direction = torch.tensor(svm.coef_[0],
                             dtype=torch.float32)
    
    direction = (direction/direction.norm())
    return direction 

def get_direction(method,latents,labels):
    if method == 'mean':
        return mean_direction(latents,labels)
    elif method == 'logistic':
        return logistic_direction(latents,labels)
    elif method == 'svm':
        return svm_direction(latents,labels)
    else:
        raise ValueError(f"Unknown method: {method}")

def main():
    dataset = CelebADataset(cfg.data_dir)
    loader = DataLoader(dataset,
                     batch_size=256,shuffle=False,
                     num_workers=cfg.num_workers)
    
    model = load_model()
    directions = {}
    target_attrs = [
        'Smiling',
        'Male',
        'Young',
        'Eyeglasses'
    ]

    methods = ['mean','logistic','svm']

    for attr_name in target_attrs:
        attr_idx = get_attribute_index(dataset,attr_name)

        for method in methods:
            print(f"Computing {attr_name} [{method}]")
        
            direction = compute_direction(model,loader,attr_idx,method=method)
            key = f'{attr_name}_{method}'
            directions[key] = direction 

    save_path = os.path.join(cfg.checkpoint_dir,
                                "attribute_directions.pt")
    
    torch.save(directions,save_path)
    print(f"Saved directions to "
          f"{save_path}")


# pca 
def plot_pca(latents,labels,save_path=None,title='Latent PCA'):
    pca  = PCA(n_components=2)
    z_2d = pca.fit_transform(latents)

    attrs = labels.keys()

    for label in attrs:

        plt.figure(figsize=(6,5))
        if labels is not None:
            sc = plt.scatter(
                z_2d[:,0],
                z_2d[:,1],
                c=labels[label],
                cmap="RdYlGn",
                alpha=0.4,
                s=3
            )
            plt.colorbar(sc)
        else:
            plt.scatter(
                z_2d[:,0],
                z_2d[:,1],
                alpha=0.4,
                s=3
            )
        plt.title(f"{title} - {label}")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        
        if save_path:
            plt.savefig(f"{save_path}/pca_{label}.png",dpi=150,bbox_inches="tight")
        plt.close()


# tsne 
def plot_tsne(latents,labels, save_path=None,title="Latent t-SNE"):
    n = 10000
    idx = np.random.choice(
        len(latents),
        n,
        replace=False
    )

    latents_sub = latents[idx]
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        init="pca",
        learning_rate="auto",
        random_state=42
    )
    z_2d = tsne.fit_transform(latents_sub)
    
    attrs = labels.keys()
    for label in attrs:

        plt.figure(figsize=(6,5))
        if labels is not None:
            sc = plt.scatter(
                z_2d[:,0],
                z_2d[:,1],
                c=labels[label][idx],
                cmap="RdYlGn",
                alpha=0.4,
                s=3
            )
            plt.colorbar(sc)
        else:
            plt.scatter(
                z_2d[:,0],
                z_2d[:,1],
                alpha=0.4,
                s=3
            )
        plt.title(f"{title} - {label}")
        
        if save_path:
            plt.savefig(f"{save_path}/tsne_{label}.png",dpi=150,bbox_inches="tight")
        plt.close()

@torch.no_grad()
def main_plot():
    pca_path = os.path.join(cfg.plot_path,"pca_plots")
    tsne_path = os.path.join(cfg.plot_path,"tsne_plots")
    os.makedirs(pca_path,exist_ok=True)
    os.makedirs(tsne_path,exist_ok=True)
    dataset = CelebADataset(cfg.data_dir)
    loader = DataLoader(dataset,
                     batch_size=256,shuffle=False,
                     num_workers=cfg.num_workers)
    
    model = load_model()
    target_attrs = [
        'Smiling',
        'Male',
        'Young',
        'Eyeglasses'
    ]

    attr_idx = [get_attribute_index(dataset,attr_name) for attr_name in target_attrs]

    latents = []
    labels = {attr: [] for attr in target_attrs}
    for images, attrs in loader:
        images = images.to(device)
        mu, _ = model.encoder(images)
        latents.append(mu.cpu())
        for attr, idx in zip(target_attrs,attr_idx):
            labels[attr].append(attrs[:,idx])
    latents = torch.cat(latents,dim=0).cpu().numpy()

    for attr in target_attrs:
        labels[attr] = torch.cat(labels[attr],dim=0).cpu().numpy()
    # save pca and tsne 
    plot_pca(latents,labels,save_path=f"{pca_path}",title=f"Latent PCA")
    plot_tsne(latents,labels,save_path=f"{tsne_path}",title=f"Latent t-SNE")
    
    # bar plot for smile only 
    mean_smile     = latents[labels['Smiling']==1].mean(0)
    mean_nonsmile  = latents[labels['Smiling']==0].mean(0)

    effect = mean_smile - mean_nonsmile
    plt.figure(figsize=(6,5))
    plt.bar(range(cfg.latent_dim), np.abs(effect))
    plt.title(f"Smile Effect")
    plt.savefig(f"{cfg.plot_path}/smile_bar_effect.png",dpi=150,bbox_inches="tight")
    plt.close()


if __name__ == '__main__':
    main()
    main_plot()