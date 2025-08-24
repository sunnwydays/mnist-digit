# torch doesnt support cuda 13 yet, so do this:
#pip uninstall torch torchvision -y
#pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu124

import torch
from dataset import get_loaders, get_mnist_data
from model import CNN
from train import train
from test import test
from visualize import visualize

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    loaders = get_loaders()
    model = CNN().to(device)

    train(model, loaders, device, epochs=20)
    test(model, loaders, device)

    torch.save(model.state_dict(), "mnist_model.pth")

if __name__ == "__main__":
    main()