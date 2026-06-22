import os 
import torch 
import torch.nn as nn 
import torch.nn.functional as F 
from torch.utils.data import random_split,DataLoader 
from tqdm import tqdm

from config import cfg 
from dataset import CelebADataset
from models.vae import VAE, vae_loss 

import matplotlib.pyplot as plt
from torchvision.utils import make_grid
import csv

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

def get_beta(epoch):
    return min(cfg.beta,
              cfg.beta*epoch/max(cfg.kl_warmup_epochs,1))

def save_checkpoint(epoch,model,optimizer):
    os.makedirs(cfg.checkpoint_dir,exist_ok=True)
    path = os.path.join(cfg.checkpoint_dir,f"vae_epoch_{epoch}.pt")

    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer":optimizer.state_dict()
    },
              path)
    print(f"Saved {path}")

@torch.no_grad()
def visualize_reconstructions(vae, loader, epoch, device, save_dir="checkpoints"):
    vae.eval()

    images, _ = next(iter(loader))
    images = images.to(device)

    mu, logvar = vae.encoder(images)

    recon_logits = vae.decoder(mu)

    recon = torch.sigmoid(recon_logits)

    # create side-by-side grid
    comparison = torch.cat([images.cpu(), recon.cpu()], dim=0)

    grid = make_grid(comparison, nrow=images.size(0), normalize=False)

    plt.figure(figsize=(12, 6))
    plt.imshow(grid.permute(1, 2, 0))
    plt.axis("off")
    plt.title(f"Reconstructions Epoch {epoch}")

    import os
    os.makedirs(save_dir, exist_ok=True)

    path = f"{save_dir}/recon_epoch_{epoch}.png"
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close()

    print(f"[Saved] {path}")

def main():
    dataset = CelebADataset(cfg.data_dir)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size]
    )
    loader = DataLoader(train_dataset,
                       batch_size=cfg.batch_size,
                       shuffle=True,
                       num_workers=cfg.num_workers,
                       pin_memory=True)
    val_loader = DataLoader(val_dataset,
                            batch_size=cfg.batch_size//2,
                            shuffle=False,
                            num_workers=cfg.num_workers,
                            pin_memory=True)

    model = VAE(latent_dim=cfg.latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(),lr=cfg.lr)

    train_loss_history = []
    recon_history = []
    kl_history = []
    beta_history = []

    for epoch in range(cfg.epochs):
        model.train()

        beta = get_beta(epoch)
        # loss 
        total_loss = 0
        total_recon = 0
        total_kl = 0

        pbar = tqdm(loader,
                   desc=f"Epoch {epoch+1}/{cfg.epochs}")

        for images, _ in pbar:
            images = images.to(device)
            optimizer.zero_grad()

            logits, mu, logvar = model(images)
            loss, recon, kl = vae_loss(images,logits,mu,logvar,beta)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon
            total_kl += kl

            pbar.set_postfix(loss=f"{loss.item():.2f}",recon=f"{recon:.2f}",
                             kl=f"{kl:.2f}",
                             beta=f"{beta:.2f}")
        n = len(loader)
        avg_loss = total_loss / n
        avg_recon = total_recon / n
        avg_kl = total_kl / n
        train_loss_history.append(avg_loss)
        recon_history.append(avg_recon)
        kl_history.append(avg_kl)
        beta_history.append(beta)
        
        print(f"Epoch {epoch+1}: "
              f"loss={avg_loss:.3f} " f"recon={avg_recon:.3f} " f"kl={avg_kl:.3f}")

        if((epoch+1)%cfg.checkpoint_every == 0):
            visualize_reconstructions(model,val_loader,epoch+1,device,save_dir='reconstructions')
            save_checkpoint(epoch+1,model,optimizer)
        final_path = os.path.join(cfg.checkpoint_dir,"vae_final.pt")
        torch.save(model.state_dict(),final_path)
        print(f"Saved final model to "f"{final_path}")

    log_file = os.path.join(cfg.checkpoint_dir, "metrics.csv")

    with open(log_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "recon", "kl", "beta"])
    
        for i in range(len(train_loss_history)):
            writer.writerow([
                i+1,
                train_loss_history[i],
                recon_history[i],
                kl_history[i],
                beta_history[i]
            ])

if __name__ == '__main__':
    main()