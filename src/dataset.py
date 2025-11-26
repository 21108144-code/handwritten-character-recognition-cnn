import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

def get_mapping(dataset_name):
    if dataset_name == 'MNIST':
        return {i: str(i) for i in range(10)}
    elif dataset_name == 'EMNIST':
        # EMNIST Balanced mapping (47 classes)
        # 0-9: digits
        # 10-35: uppercase (A-Z)
        # 36-46: lowercase (a, b, d, e, f, g, h, n, q, r, t)
        mapping = {}
        for i in range(10):
            mapping[i] = str(i)
        for i in range(10, 36):
            mapping[i] = chr(i - 10 + ord('A'))
        
        # Specific lowercase letters in Balanced split
        # These correspond to classes 36-46
        lowercase_chars = ['a', 'b', 'd', 'e', 'f', 'g', 'h', 'n', 'q', 'r', 't']
        for i in range(36, 47):
            mapping[i] = lowercase_chars[i - 36]
            
        return mapping
    return {}

def get_dataloaders(dataset_name='MNIST', batch_size=64, root='./data', split='balanced'):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)) # Mean and std for MNIST/EMNIST
    ])

    if dataset_name == 'MNIST':
        train_dataset = datasets.MNIST(root=root, train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST(root=root, train=False, download=True, transform=transform)
        mapping = {i: str(i) for i in range(10)}
    
    elif dataset_name == 'EMNIST':
        # EMNIST images are rotated 90 degrees and flipped by default in torchvision
        # We need to fix this to match standard orientation
        emnist_transform = transforms.Compose([
            lambda img: transforms.functional.rotate(img, -90),
            lambda img: transforms.functional.hflip(img),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = datasets.EMNIST(root=root, split=split, train=True, download=True, transform=emnist_transform)
        test_dataset = datasets.EMNIST(root=root, split=split, train=False, download=True, transform=emnist_transform)
        
        # EMNIST mapping
        # The dataset class might not have a direct mapping property that is easy to use, 
        # but we can construct it.
        # For 'balanced': 47 classes.
        # 0-9: 0-9
        # 10-35: A-Z
        # 36-46: a,b,d,e,f,g,h,n,q,r,t (merged classes are mapped to uppercase)
        
        # Let's define a helper for mapping based on index
        mapping = {}
        # This is a rough mapping, we can refine it.
        # Actually, let's trust the model to learn class indices and we handle mapping at inference.
        # But for visualization we need it.
        pass

    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, train_dataset

def show_samples(dataset, mapping=None, num_samples=5):
    figure = plt.figure(figsize=(10, 2))
    cols, rows = num_samples, 1
    for i in range(1, cols * rows + 1):
        sample_idx = torch.randint(len(dataset), size=(1,)).item()
        img, label = dataset[sample_idx]
        figure.add_subplot(rows, cols, i)
        plt.title(str(label) if mapping is None else mapping.get(label, str(label)))
        plt.axis("off")
        # Transpose to (H, W, C) for matplotlib, though MNIST is (1, 28, 28)
        plt.imshow(img.squeeze(), cmap="gray")
    plt.show()

if __name__ == "__main__":
    # Test MNIST
    print("Loading MNIST...")
    train_loader, test_loader, train_dataset = get_dataloaders('MNIST')
    print(f"MNIST Train size: {len(train_loader.dataset)}")
    show_samples(train_loader.dataset)

    # Test EMNIST
    print("Loading EMNIST...")
    try:
        train_loader, test_loader, train_dataset = get_dataloaders('EMNIST', split='balanced')
        print(f"EMNIST Train size: {len(train_loader.dataset)}")
        # We need a proper mapping for EMNIST to verify
        # For now just show labels
        show_samples(train_loader.dataset)
    except Exception as e:
        print(f"Could not load EMNIST: {e}")
