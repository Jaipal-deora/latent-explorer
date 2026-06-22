import matplotlib.pyplot as plt
import torchvision
from torch.utils.data import DataLoader

from dataset import CelebADataset

from dotenv import load_dotenv
import os

load_dotenv()



def test_dataset_loading(path):
    dataset = CelebADataset(path)

    print(f"Dataset size: {len(dataset)}")

    image, attrs = dataset[0]
    print(f"Image shape: {image.shape}")
    print(f"Attrs shape: {attrs.shape}")

    assert image.shape == (3, 64, 64)

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        num_workers=4
    )

    images, attrs_batch = next(iter(loader))

    print(f"Batch image shape: {images.shape}")
    print(f"Batch attrs shape: {attrs_batch.shape}")

    assert images.shape == (16, 3, 64, 64)

    # Display a grid of images
    grid = torchvision.utils.make_grid(
        images[:16],
        nrow=4,
        normalize=True
    )

    plt.figure(figsize=(8, 8))
    plt.imshow(grid.permute(1, 2, 0))
    plt.axis("off")
    plt.title("CelebA Batch")
    # plt.show()
    plt.savefig("dataset_sample.png", bbox_inches="tight")


if __name__ == "__main__":
    path = os.getenv("DATA_DIR", "./data")
    test_dataset_loading(path)