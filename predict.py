import torch
from torchvision import transforms
from PIL import Image
import matplotlib.pyplot as plt
import random
import pandas as pd
import os

# Import our custom modules
from model import EncoderDecoder
from data_loader import Vocabulary

def load_image(image_path, transform=None):
    """Loads an image and applies transformations."""
    image = Image.open(image_path).convert("RGB")
    if transform:
        image = transform(image)
    image = image.unsqueeze(0)
    return image

def main():
    # --- Configuration ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_path = 'dataset_subset'
    model_path = 'models/encoder-decoder-epoch-5.pth'

    # --- Load Vocabulary ---
    print("Loading vocabulary...")
    labels_csv = pd.read_csv(os.path.join(dataset_path, 'labels.csv'))
    vocab = Vocabulary()
    vocab.build_vocab(labels_csv['InChI'])
    vocab_size = len(vocab)
    
    # --- Image Transformations ---
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # --- Initialize Model ---
    print("Loading the trained model...")
    model = EncoderDecoder(
        embed_size=512,
        hidden_size=512,
        vocab_size=vocab_size,
        num_layers=1
    ).to(device)
    
    model.load_state_dict(torch.load(model_path))
    model.eval()

    # --- Select a Random Image ---
    print("Selecting a random image for prediction...")
    random_idx = random.randint(0, len(labels_csv) - 1)
    image_info = labels_csv.iloc[random_idx]
    image_id = image_info['image_id']
    true_label = image_info['InChI']
    image_file_path = os.path.join(dataset_path, 'images', f"{image_id}.png")

    # --- Predict the InChI String ---
    print("Generating prediction...")
    image_tensor = load_image(image_file_path, transform).to(device)
    
    with torch.no_grad():
        features = model.encoder(image_tensor)
        
        avg_features = features.mean(dim=1)
        h = model.decoder.init_h(avg_features).unsqueeze(0)
        c = model.decoder.init_c(avg_features).unsqueeze(0)

        inputs = model.decoder.embedding(torch.tensor([vocab.char2idx['<start>']]).to(device))
        
        predicted_indices = []
        max_length = 275

        for _ in range(max_length):
            features_expanded = avg_features.unsqueeze(1)
            lstm_input = torch.cat((inputs.unsqueeze(1), features_expanded), dim=2)
            
            hiddens, (h, c) = model.decoder.lstm(lstm_input, (h, c))
            
            outputs = model.decoder.linear(hiddens.squeeze(1))
            
            predicted_idx = outputs.argmax(1)
            predicted_indices.append(predicted_idx.item())

            if predicted_idx.item() == vocab.char2idx['<end>']:
                break
            
            inputs = model.decoder.embedding(predicted_idx)

    predicted_string = ''.join([vocab.idx2char[idx] for idx in predicted_indices if idx not in {vocab.char2idx['<start>'], vocab.char2idx['<end>']}])

    # --- Display Results (Text Only) ---
    # We are commenting out the image display part to debug
    # original_image = Image.open(image_file_path)
    # plt.imshow(original_image)
    # plt.axis('off')
    
    print("\n--- Prediction Results ---")
    print(f"Image ID:   {image_id}")
    print(f"Prediction: {predicted_string}")
    print(f"    Actual: {true_label}")
    print("--------------------------")
    
    # plt.show() # Commented out the blocking call


if __name__ == '__main__':
    main()