import torch
from torchvision import datasets, transforms

from networks.LeNetMem import LeNetMem
from LUTorch.ref.lut_loader import load_lut


def main():
    lut = torch.tensor(load_lut())
    model = LeNetMem(lut)

    model_path = "weights/lenet_mnist.pth"
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    test_dataset = datasets.MNIST("data/", train=False, download=True, transform=transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"Accuracy of the model on the MNIST test images: {100 * correct / total:.2f}%")


if __name__ == "__main__":
    main()
