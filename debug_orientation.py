import torch
from src.dataset import get_dataloaders, get_mapping
import matplotlib.pyplot as plt

def check_orientation():
    print("Loading EMNIST...")
    train_loader, _, _ = get_dataloaders('EMNIST', split='balanced', batch_size=1)
    mapping = get_mapping('EMNIST')
    
    figure = plt.figure(figsize=(10, 2))
    cols, rows = 5, 1
    
    data_iter = iter(train_loader)
    
    for i in range(1, cols * rows + 1):
        img, label = next(data_iter)
        label_idx = label.item()
        char_label = mapping.get(label_idx, str(label_idx))
        
        figure.add_subplot(rows, cols, i)
        plt.title(f"Label: {char_label}")
        plt.axis("off")
        plt.imshow(img.squeeze(), cmap="gray")
        
        # Save the figure to verify without GUI
        plt.savefig("emnist_orientation_check.png")
        print(f"Saved sample {i}: Label {char_label}")

if __name__ == "__main__":
    check_orientation()
