import torch
import torch.nn as nn
from encoder import EncoderCNN
from decoder import DecoderRNN
from data_loader import Vocabulary # We need this for the test block
import pandas as pd
import os

class EncoderDecoder(nn.Module):
    """
    The complete Encoder-Decoder model that combines the EncoderCNN and DecoderRNN.
    """
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers, encoder_dim=512):
        super(EncoderDecoder, self).__init__()
        self.encoder = EncoderCNN()
        self.decoder = DecoderRNN(
            embed_size=embed_size,
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_layers=num_layers,
            encoder_dim=encoder_dim
        )
        
    def forward(self, images, captions, lengths):
        """
        The forward pass for the complete model.
        """
        features = self.encoder(images)
        outputs = self.decoder(features, captions, lengths)
        return outputs

# --- Main execution block to test the complete model ---
if __name__ == '__main__':
    # --- First, we need to know the vocab size ---
    # This is a bit of setup just for our test
    dataset_path = 'dataset_subset'
    labels_csv = pd.read_csv(os.path.join(dataset_path, 'labels.csv'))
    vocab = Vocabulary()
    vocab.build_vocab(labels_csv['InChI'])
    # ---------------------------------------------
    
    # Define model parameters
    embed_size = 512
    hidden_size = 512
    vocab_size = len(vocab)
    num_layers = 1
    
    # Simulate a batch of inputs
    dummy_images = torch.randn(8, 3, 224, 224)
    dummy_captions = torch.randint(0, vocab_size, (8, 25))
    caption_lengths = [25, 22, 20, 18, 15, 12, 10, 8]
    
    print("Initializing the complete Encoder-Decoder model...")
    model = EncoderDecoder(
        embed_size=embed_size,
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        num_layers=num_layers
    )

    print("Passing dummy data through the complete model...")
    outputs = model(dummy_images, dummy_captions, caption_lengths)

    print("\n--- Complete Model Test Results ---")
    print(f"Input images shape: {dummy_images.shape}")
    print(f"Output predictions shape: {outputs.shape}") # Should be (total_chars, vocab_size)
    print("-----------------------------------")
    print("\nComplete model is assembled and working correctly!")