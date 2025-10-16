import os
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

class Vocabulary:
    """Creates a vocabulary to map characters to numerical indices."""
    def __init__(self):
        # Initialize with special tokens for padding, start, end, and unknown characters
        self.char2idx = {"<pad>": 0, "<start>": 1, "<end>": 2, "<unk>": 3}
        self.idx2char = {0: "<pad>", 1: "<start>", 2: "<end>", 3: "<unk>"}

    def __len__(self):
        return len(self.char2idx)

    def build_vocab(self, text_series):
        """Builds the vocabulary from a pandas series of strings."""
        chars = set()
        for text in text_series:
            chars.update(list(text))
        
        # Add each unique character to the vocabulary
        for char in sorted(list(chars)):
            if char not in self.char2idx:
                idx = len(self.char2idx)
                self.char2idx[char] = idx
                self.idx2char[idx] = char
        print(f"Vocabulary built with {len(self.char2idx)} unique tokens.")

class MoleculeDataset(Dataset):
    """Custom PyTorch Dataset for loading molecule images and InChI labels."""
    def __init__(self, data_folder, vocab, transform=None):
        self.data_folder = data_folder
        self.image_folder = os.path.join(data_folder, 'images')
        self.labels_df = pd.read_csv(os.path.join(data_folder, 'labels.csv'))
        self.vocab = vocab
        self.transform = transform

    def __len__(self):
        return len(self.labels_df)

    def __getitem__(self, idx):
        # 1. Get image ID and label from the dataframe
        image_id = self.labels_df.iloc[idx]['image_id']
        inchi_label = self.labels_df.iloc[idx]['InChI']
        
        # 2. Load the image
        image_path = os.path.join(self.image_folder, f"{image_id}.png")
        image = Image.open(image_path).convert("RGB")
        
        # 3. Apply image transformations
        if self.transform:
            image = self.transform(image)
        
        # 4. Tokenize the InChI string (convert characters to numbers)
        tokens = []
        tokens.append(self.vocab.char2idx["<start>"]) # Add start token
        tokens.extend([self.vocab.char2idx.get(char, self.vocab.char2idx["<unk>"]) for char in inchi_label])
        tokens.append(self.vocab.char2idx["<end>"])   # Add end token
        
        label_tensor = torch.LongTensor(tokens)
        
        return image, label_tensor

# --- Main execution block to test that everything works ---
if __name__ == '__main__':
    # [cite_start]Define the image transformations mentioned in the project report [cite: 33]
    image_transforms = transforms.Compose([
        transforms.Resize((224, 224)), # Resize all images to a consistent 224x224 pixels
        transforms.ToTensor(),         # Convert image to a PyTorch Tensor
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]), # Normalize pixel values
    ])

    # 1. Define the path to your dataset subset
    dataset_path = 'dataset_subset'
    
    # 2. Build the vocabulary
    print("Building vocabulary...")
    labels_csv = pd.read_csv(os.path.join(dataset_path, 'labels.csv'))
    vocab = Vocabulary()
    vocab.build_vocab(labels_csv['InChI'])
    
    # 3. Create an instance of our dataset
    print("\nInitializing dataset...")
    dataset = MoleculeDataset(data_folder=dataset_path, vocab=vocab, transform=image_transforms)
    
    # 4. Test it by loading the first sample
    print(f"Dataset contains {len(dataset)} samples.")
    img_tensor, lbl_tensor = dataset[0]
    
    print("\n--- Testing the first sample ---")
    print(f"Image tensor shape: {img_tensor.shape}") # Should be [3, 224, 224]
    print(f"Label tensor shape: {lbl_tensor.shape}")
    print(f"First few label tokens: {lbl_tensor[:10]}")
    print("--------------------------------")
    print("\nData loader setup is complete and working!")