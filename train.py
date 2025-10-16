# Final Training Cell Code for Google Colab

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import pandas as pd

# --- Hyperparameters ---
embed_size = 512
hidden_size = 512
num_layers = 1
num_epochs = 5
# --- NEW: Increase batch_size for the powerful cloud GPU ---
batch_size = 64
learning_rate = 1.6e-3

# --- NEW: Set start_epoch to 4 to resume correctly ---
start_epoch = 4

# --- Model save directory ---
model_save_dir = 'models_attention'
drive_save_dir = '/content/drive/MyDrive/models_attention' # Path to save on Google Drive

# --- Setup ---
os.makedirs(model_save_dir, exist_ok=True)
os.makedirs(drive_save_dir, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# --- Data Loading (Already done in previous cells, but we need the vocab) ---
print("Loading data and building vocabulary...")
dataset_path = 'dataset_subset'
labels_csv = pd.read_csv(os.path.join(dataset_path, 'labels.csv'))
vocab = Vocabulary()
vocab.build_vocab(labels_csv['InChI'])
vocab_size = len(vocab)

image_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

dataset = MoleculeDataset(data_folder=dataset_path, vocab=vocab, transform=image_transforms)

data_loader = DataLoader(
    dataset=dataset,
    batch_size=batch_size,
    shuffle=True,
    collate_fn=collate_fn,
    num_workers=2 # Can use a couple of workers on Colab
)

# --- Model Initialization ---
print("Initializing ATTENTION model, loss function, and optimizer...")
model = EncoderDecoder(
    embed_size=embed_size,
    hidden_size=hidden_size,
    vocab_size=vocab_size,
    num_layers=num_layers
).to(device)

# Load the saved model from the last completed epoch (epoch 3)
model_path = f'{model_save_dir}/attention-model-epoch-{start_epoch - 1}.pth'
if os.path.exists(model_path):
    print(f"Loading saved model from: {model_path}")
    model.load_state_dict(torch.load(model_path))

criterion = nn.CrossEntropyLoss(ignore_index=vocab.char2idx["<pad>"])
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# --- Training Loop ---
print("Starting/Resuming training...")
total_steps = len(data_loader)

for epoch in range(start_epoch - 1, num_epochs):
    for i, (images, captions, lengths) in enumerate(data_loader):
        images = images.to(device)
        captions = captions.to(device)
        
        targets = captions[:, 1:]
        
        outputs = model(images, captions, [l - 1 for l in lengths])
        
        packed_targets = nn.utils.rnn.pack_padded_sequence(targets, [l - 1 for l in lengths], batch_first=True, enforce_sorted=False).data
        
        loss = criterion(outputs, packed_targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 100 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i}/{total_steps}], Loss: {loss.item():.4f}')

    print(f"Epoch {epoch+1} finished. Saving model...")
    # Save to both Colab and Google Drive for safety
    final_model_path = f'{model_save_dir}/attention-model-epoch-{epoch+1}.pth'
    final_drive_path = f'{drive_save_dir}/attention-model-epoch-{epoch+1}.pth'
    torch.save(model.state_dict(), final_model_path)
    torch.save(model.state_dict(), final_drive_path)
    print(f"Model saved to Google Drive at: {final_drive_path}")

print("Training complete!")