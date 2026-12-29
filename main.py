from torchvision import transforms
from torch.utils.data import Dataset , DataLoader , Subset
import os
from PIL import Image 

import torch.nn as nn
import torch
from torch.optim import Adam
from torchvision.utils import make_grid , save_image

import matplotlib.pyplot as plt

import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
images_path = "images"

class CelebA(Dataset):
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
        image = Image.open(img_path).convert('RGB')

        if self.transform:
            return self.transform(image)

        return image


transform = transforms.Compose([
    transforms.Resize((64,64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=(0.5 , 0.5, 0.5), std=(0.5 , 0.5 ,0.5))
    ]
)

class WassersteinLoss(nn.Module):
    def __init__(self):
        super().__init__()
        pass
    def forward(self,score , label):
        n = len(score)
        l = -torch.sum(score * label)/n
        return l

def GradientPenalty(critic , real , fake):
    alphas = torch.rand((len(real) , 1, 1 ,1) , device=real.device)
    fake = fake.detach()
    dir = fake - real
    interpolated_images = (real + dir * alphas).requires_grad_(True)
    score = critic(interpolated_images)
    grad = torch.autograd.grad(
        outputs=score , 
        inputs=interpolated_images,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
    )[0]
    grad = grad.view(grad.size(0) , -1)
    norm = torch.norm(grad, p=2 , dim =1)
    gp = torch.mean((norm - 1)**2 )
    return gp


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

            nn.ConvTranspose2d(64 , 32 , kernel_size= 4 , stride= 2 , padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),

            nn.Conv2d(32, 3, 3, 1, 1, bias=False),

            nn.Tanh()
        )
        self.optimizer = Adam(self.model.parameters(),lr=2e-4, betas=(0.5, 0.999))

    def forward(self, x):
        return self.model(x)

class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(3 , 32 , 4 , 2 ,1 , bias=False),
            nn.LeakyReLU(0.2),

            nn.Conv2d(32 , 64 , 4 , 2 ,1 , bias=False),
            nn.LeakyReLU(0.2),

            nn.Conv2d(64 , 128 , 4 , 2 ,1 , bias=False),
            nn.LeakyReLU(0.2),

            nn.Conv2d(128 , 256, 4 , 2 ,1 , bias=False),
            nn.LeakyReLU(0.2),

            nn.Conv2d(256, 1, 4, 1, 0),
            nn.Flatten(),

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
        self.loss_fn = WassersteinLoss()
        self.device = device
        self.lamba_gp = 10

    def train_step(self , real_images):

        for _ in range(5):
            fake_latent =  torch.randn((len(real_images) , self.latent_dim)).to(self.device)
            fake_images = self.generator(fake_latent)

            self.discriminator.optimizer.zero_grad()

            real_score = self.discriminator(real_images)
            fake_score = self.discriminator(fake_images.detach())

            real_loss = self.loss_fn(real_score , 1)
            fake_loss = self.loss_fn(fake_score , -1)

            gp = GradientPenalty(self.discriminator, real_images , fake_images)

            d_loss = (
                real_loss + fake_loss + gp * self.lamba_gp
                )
            d_loss.backward()

            self.discriminator.optimizer.step()

        for p in self.discriminator.parameters():
            p.requires_grad_(False)

        self.generator.optimizer.zero_grad()
        g_loss = self.loss_fn(self.discriminator(fake_images) , 1)

        g_loss.backward()
        self.generator.optimizer.step()

        for p in self.discriminator.parameters():
                    p.requires_grad_(True)
        return g_loss.item() , d_loss.item()


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(images_path, exist_ok=True)

    start = time.perf_counter()
    
    celeb_data = CelebA("dataset/img_align_celeba" , transform)

    indices = torch.randperm(len(celeb_data))[:50000].tolist()
    celeb_data = Subset(celeb_data,indices=indices)
    celeb_data_loader = DataLoader(
        dataset=celeb_data,
        batch_size=32,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        persistent_workers=True
    )
    print(f"Time taken to load Data : {time.perf_counter() - start}")

    gan = GAN(100,device).to(device)
    epochs = 75
    g_loss_history = []
    d_loss_history = []
    g_epoch_loss_history = []
    d_epoch_loss_history = []

    fixed_noise = torch.randn((5, 100), device=device)
    samples_per_epoch = []

    print("Dataset size:", len(celeb_data))
    print("Batches per epoch:", len(celeb_data_loader))

    for e in range(epochs):
        print("Batch loading:", time.perf_counter() - start)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        d_avg_loss = 0
        g_avg_loss = 0
        samples = 0
        for x in celeb_data_loader:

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
        epoch_time = time.perf_counter() - start
        print(f"Epoch : {e+1} | d_loss : {d_avg_loss / samples} | g_loss : {g_avg_loss /samples} | Time : {epoch_time:.4f}")

        gan.generator.eval()
        with torch.no_grad():
            samples_per_epoch.append(gan.generator(fixed_noise).cpu())
        gan.generator.train()
    torch.cuda.synchronize()
    print(torch.cuda.max_memory_allocated() / 1024**3, "GB")
    torch.save(gan.state_dict(),"WGAN_weightsv2")
    # gan.load_state_dict(torch.load("WGAN_weightsv3"))

    plt.plot(g_epoch_loss_history,c="blue" , label="g_loss")
    plt.plot(d_epoch_loss_history,c="red" , label= "d_loss")
    plt.title("Loss per epoch")
    plt.legend()
    plt.savefig(f"{images_path}/WGANEpochv2.png")
    plt.show()

    plt.plot(g_loss_history,c="blue" , label="g_loss")
    plt.plot(d_loss_history,c="red" , label= "d_loss")
    plt.title("Loss over batch")
    plt.legend()
    plt.savefig(f"{images_path}/WGANBatchv2.png")
    plt.show()


    all_images = torch.cat(samples_per_epoch)  
    grid = make_grid(all_images, nrow=5, normalize=True, value_range=(-1, 1), padding=2)

    save_image(grid, f"{images_path}/WGANsamples_all_epochsv2.png")