import torch 
import torch.nn as nn 
import torch.nn.functional as F 

class Encoder(nn.Module):
    def __init__(self,latent_dim=128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3,32,4,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(32,64,4,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(64,128,4,stride=2,padding=1), nn.ReLU(),
            nn.Conv2d(128,256,4,stride=2,padding=1), nn.ReLU(),
        )

        self.fc_mu = nn.Linear(256*4*4,latent_dim)
        self.fc_logvar = nn.Linear(256*4*4,latent_dim)

    def forward(self,x):
        h = self.conv(x).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)
    
class Decoder(nn.Module):
    def __init__(self,latent_dim=128):
        super().__init__()
        self.fc = nn.Linear(latent_dim,256*4*4)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256,128,4,stride=2,padding=1), nn.ReLU(),
            nn.ConvTranspose2d(128,64,4,stride=2,padding=1), nn.ReLU(),
            nn.ConvTranspose2d(64,32,4,stride=2,padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32,3,4,stride=2,padding=1),# nn.Sigmoid(),
        )
    def forward(self,z):
        return self.deconv(self.fc(z).view(-1,256,4,4))
    

class VAE(nn.Module):
    def __init__(self,latent_dim=128):
        super().__init__()
        self.encoder = Encoder(latent_dim=latent_dim)
        self.decoder = Decoder(latent_dim=latent_dim)

    def reparameterize(self,mu,logvar):
        std = torch.exp(0.5* logvar)
        eps = torch.randn_like(std) # the trick: gradient flows through mu, std
        return mu + eps*std 

    def forward(self,x):
        mu,logvar = self.encoder(x)
        z = self.reparameterize(mu,logvar)
        return self.decoder(z), mu, logvar

def vae_loss(x,x_recon,mu,logvar,beta=1.0):
    recon = F.binary_cross_entropy_with_logits(x_recon,x,reduction='sum') / x.size(0) #binary_cross_entropy
    kl = -0.5 * torch.sum(1+logvar-mu.pow(2)-logvar.exp())/x.size(0)
    return recon + beta * kl, recon.item(), kl.item()