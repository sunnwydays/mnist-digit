    
import torch
from dataset import get_mnist_data
from model import CNN
from visualize import visualize_dataset, visualize_image

from PIL import Image
from torchvision import transforms

digits={
    "data/digits/digit2.jpg": 2,
    "data/digits/digit5.jpg": 5,
    "data/digits/digit8.jpg": 8,
    "data/digits/digit8_eyes.jpg": 8,
}

def classify():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = CNN().to(device)          # recreate model structure
    model.load_state_dict(torch.load("mnist_model.pth"))
    model.eval()

    # Define preprocessing for non-MNIST images
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),   # RGB → 1 channel
        transforms.Resize((28, 28)),                   # resize to MNIST size
        transforms.ToTensor(),                         # convert to tensor [0,1]
        transforms.Normalize((0.1307,), (0.3081,))     # same normalization as training
    ])

    for file, target in digits.items():
        try:
            img = Image.open(file)
            img_tensor = transform(img)
            visualize_image(model, img_tensor, target, device)
        except FileNotFoundError:
            continue

    _, test_data = get_mnist_data()
    visualize_dataset(model, test_data, index=0, device=device)
    visualize_dataset(model, test_data, index=1, device=device)
    visualize_dataset(model, test_data, index=2, device=device)

if __name__ == '__main__':
    classify()