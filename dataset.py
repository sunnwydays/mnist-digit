from torchvision import datasets, transforms
from torchvision.transforms import ToTensor, Normalize
from torch.utils.data import DataLoader

def get_loaders(batch_size=100, num_workers=0):
    train_data, test_data = get_mnist_data()

    print("done loading dataset")

    print(train_data)
    print(train_data.data.shape)

    loaders = {
        'train': DataLoader(train_data,
                            batch_size=batch_size,
                            num_workers=num_workers,
                            shuffle=True),
        'test': DataLoader(test_data,
                        batch_size=batch_size,
                        num_workers=num_workers,
                        shuffle=True)
    }

    return loaders


def get_mnist_data():
    # Define transformations (to tensor + normalize)
    transform = transforms.Compose([
        ToTensor(),  # convert PIL images to tensors
        Normalize((0.1307,), (0.3081,))  # normalize to mean/std
    ])
    
    train_data = datasets.MNIST(
        root='data', train=True, download=True, transform=transform
    )
    test_data = datasets.MNIST(
        root='data', train=False, download=True, transform=transform
    )
    
    return train_data, test_data