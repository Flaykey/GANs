from torchvision import transforms
from torch.utils.data import Dataset , DataLoader
import os
from PIL import Image 

import torch.nn as nn
import torch
from torch.optim import Adam
from torchvision.utils import make_grid

import matplotlib.pyplot as plt

import time

images_path = "images"


class RealDataSet(Dataset):
    def __init__(self,root_dir , transform = None):
        self.root = root_dir
        self.transform = transform
        valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
        self.image_files = [
            f for f in os.listdir(self.root) 
            if f.lower().endswith(valid_exts)
        ]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        img_path = os.path.join(self.root, self.image_files[index])
        image = Image.open(img_path).convert('L')

        if self.transform:
            return self.transform(image)

        return image

transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5,), std=(0.5,))
    ]
)


class Generator(nn.Module):

    def __init__(self,latent_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Unflatten(-1,(latent_dim, 1 , 1)),

            nn.ConvTranspose2d(latent_dim ,512 , kernel_size= 4 , stride= 1 , padding=0, bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(512 ,256 , kernel_size= 4 , stride= 2 , padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(256 , 128 , kernel_size= 4 , stride= 2 , padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(128 , 64 , kernel_size= 4 , stride= 2 , padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(),

            nn.ConvTranspose2d(64 , 1 , kernel_size=4, stride=2, padding=1 , bias=False),
            nn.Tanh()
        )
        self.optimizer = Adam(self.model.parameters(),lr=2e-4, betas=(0.5, 0.999))

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(1 , 64 , 4 , 2 ,1 , bias=False),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64 , 128 , 4 , 2 ,1 , bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),


            nn.Conv2d(128 , 256, 4 , 2 ,1 , bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),


            nn.Conv2d(256 , 512, 4 , 2 ,1 , bias=False),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2),


            nn.Conv2d(512 , 1 , 4 , 1 ,0 ),
            nn.Flatten(),
            nn.Sigmoid()

        )
        self.optimizer = Adam(self.model.parameters(),lr=2e-4, betas=(0.5, 0.999))


    def forward(self, x):
        return self.model(x)

class  GAN(nn.Module):
    def __init__(self , latent_dim,device = "cpu"):
        super().__init__()
        self.generator = Generator(latent_dim=latent_dim)
        self.discriminator = Discriminator()
        self.latent_dim = latent_dim
        self.loss_fn = nn.BCELoss()
        self.device = device

    def train_step(self , real_images):
        fake_latent =  torch.randn((len(real_images) , self.latent_dim)).to(self.device)
        fake_images = self.generator(fake_latent)


        self.discriminator.optimizer.zero_grad()

        real_score = self.discriminator(real_images)
        real_label = torch.empty_like(real_score).uniform_(0.8, 1.0).to(device)

        fake_score = self.discriminator(fake_images.detach())
        fake_label = torch.empty_like(fake_score).uniform_(0.0, 0.2).to(device)

        real_loss = self.loss_fn(real_score , real_label)
        
        fake_loss = self.loss_fn(fake_score , fake_label)

        d_loss = (real_loss + fake_loss) / 2.0
        d_loss.backward()
        self.discriminator.optimizer.step()

        self.generator.optimizer.zero_grad()
        g_loss = self.loss_fn(self.discriminator(fake_images) ,torch.ones_like(fake_score))

        g_loss.backward()
        self.generator.optimizer.step()
        return g_loss.item() , d_loss.item()

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    real_data = RealDataSet("dataset" , transform)
    real_data_loader = DataLoader(
        dataset=real_data,
        batch_size=128,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    gan = GAN(100,device).to(device)
    epochs = 200
    g_loss_history = []
    d_loss_history = []
    g_epoch_loss_history = []
    d_epoch_loss_history = []

    fixed_noise = torch.randn((5, 100), device=device)
    samples_per_epoch = []

    for e in range(epochs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start_timer = time.perf_counter()
        d_avg_loss = 0
        g_avg_loss = 0
        samples = 0
        for x in real_data_loader:
            x = x.to(device , non_blocking=True)
            g_loss , d_loss =  gan.train_step(x)
            g_avg_loss += g_loss 
            d_avg_loss += d_loss
            samples += 1
            g_loss_history.append(g_loss)
            d_loss_history.append(d_loss)
        g_epoch_loss_history.append(g_avg_loss / samples)
        d_epoch_loss_history.append(d_avg_loss / samples)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        epoch_time = time.perf_counter() - start_timer
        print(f"Epoch : {e+1} | d_loss : {d_avg_loss / samples} | g_loss : {g_avg_loss /samples} | Time : {epoch_time:.4f}")

        gan.generator.eval()
        with torch.no_grad():
            samples_per_epoch.append(gan.generator(fixed_noise).cpu())
        gan.generator.train()

    torch.save(gan.state_dict(),"gan_weightsv3")
    # gan.load_state_dict(torch.load("gan_weightsv1"))

    plt.plot(g_epoch_loss_history,c="blue" , label="g_loss")
    plt.plot(d_epoch_loss_history,c="red" , label= "d_loss")
    plt.title("Loss per epoch")
    plt.legend()
    plt.savefig(f"{images_path}/g_lossVS_lossEpochv3.png")
    plt.show()

    plt.plot(g_loss_history,c="blue" , label="g_loss")
    plt.plot(d_loss_history,c="red" , label= "d_loss")
    plt.title("Loss over batch")
    plt.legend()
    plt.savefig(f"{images_path}/g_lossVS_lossBatchv3.png")
    plt.show()

    latent = torch.randn((5, 100), device=device)

    all_images = torch.cat(samples_per_epoch)  # (epochs*5, 1, 64, 64)
    grid = make_grid(all_images, nrow=5, normalize=True, value_range=(-1, 1), padding=2)

    os.makedirs(images_path, exist_ok=True)
    plt.figure(figsize=(8, 1.6 * epochs))
    plt.imshow(grid.permute(1, 2, 0).numpy())
    plt.axis("off")
    plt.title("Rows: epoch 1 (top) to last epoch 200 (bottom)")
    plt.savefig(f"{images_path}/samples_all_epochsv3.png", bbox_inches="tight", dpi=150)
    plt.show()