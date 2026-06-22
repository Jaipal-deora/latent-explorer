from torch.utils.data import Dataset
from torchvision import transforms
import os 
from PIL import Image
from config import cfg 
import pandas as pd 

class CelebADataset(Dataset):
    def __init__(self,root):
        self.root = root 
        self.image_dir = os.path.join(root,"img_align_celeba/img_align_celeba/")
        attr_file = os.path.join(root,"list_attr_celeba.csv")

        self.attrs = pd.read_csv(attr_file,index_col='image_id') # ,sep=r"\s+", skiprows=1)
                                 
        self.image_files = self.attrs.index.tolist()#sorted([f for f in os.listdir(self.image_dir) if f.endswith((".jpg",".png"))])
        
        self.transform = transforms.Compose([
            transforms.CenterCrop(128),
            transforms.Resize((64,64)),
            transforms.ToTensor() # [0,1]
        ])

        self.attr_names = list(self.attrs.columns)

    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self,idx):
        filename = self.image_files[idx]

        img_path = os.path.join(
            self.image_dir,
            filename
        )

        image = Image.open(
            img_path
        ).convert("RGB")

        image = self.transform(image)

        attrs = self.attrs.iloc[idx].values

        attrs = (attrs > 0).astype("float32")

        return image, attrs
