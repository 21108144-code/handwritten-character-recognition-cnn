import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import argparse
from src.model import CharacterCNN
from src.dataset import get_mapping

def load_model(model_path, num_classes=10, device='cpu'):
    model = CharacterCNN(num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def predict_image(model, image_path, device='cpu'):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    image = Image.open(image_path)
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(image_tensor)
        probabilities = F.softmax(output, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][prediction].item()
        
    return prediction, confidence

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Character")
    parser.add_argument("--image", type=str, required=True, help="Path to image")
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--dataset", type=str, default="MNIST", choices=["MNIST", "EMNIST"], help="Dataset used for training")
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if args.dataset == 'MNIST':
        num_classes = 10
    elif args.dataset == 'EMNIST':
        num_classes = 47
        
    model = load_model(args.model, num_classes=num_classes, device=device)
    mapping = get_mapping(args.dataset)
    
    pred, conf = predict_image(model, args.image, device=device)
    
    label = mapping.get(pred, str(pred))
    print(f"Prediction: {label} (Confidence: {conf:.2f})")
