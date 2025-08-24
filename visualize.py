import matplotlib.pyplot as plt
import torch

def visualize_image(model, data, target, device='cpu'):
    model.eval()
    data = data.unsqueeze(0).to(device)

    # Forward pass
    with torch.no_grad():  # no gradients needed for inference
        output = model(data)
        prediction = output.argmax(dim=1, keepdim=True).item()
    
    print(f"Prediction: {prediction}, Ground truth: {target}")
    
    image = data.squeeze().cpu().numpy()
    
    plt.imshow(image, cmap='gray')
    plt.title(f"Prediction: {prediction}, Ground truth: {target}")
    plt.axis('off')
    plt.show()

def visualize_dataset(model, dataset, index=0, device='cpu'):
    """
    Shows the image at `dataset[index]`, runs the model on it,
    and prints the predicted class.
    """
    data, target = dataset[index]
    visualize_image(model, data, target, device)