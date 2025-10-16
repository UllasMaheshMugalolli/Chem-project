import torch
import torch.nn as nn
import torch.nn.functional as F

# --- NEW: Attention Module ---
class Attention(nn.Module):
    """
    Attention Network.
    """
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super(Attention, self).__init__()
        # Linear layer to transform encoder's output
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        # Linear layer to transform decoder's output
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        # Linear layer to calculate a score from the combined transformations
        self.full_att = nn.Linear(attention_dim, 1)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, encoder_out, decoder_hidden):
        # encoder_out shape: (batch_size, num_pixels, encoder_dim)
        # decoder_hidden shape: (batch_size, decoder_dim)
        
        att1 = self.encoder_att(encoder_out)  # (batch_size, num_pixels, attention_dim)
        att2 = self.decoder_att(decoder_hidden) # (batch_size, attention_dim)
        
        # Calculate the score (alpha)
        att = self.full_att(self.relu(att1 + att2.unsqueeze(1))).squeeze(2)  # (batch_size, num_pixels)
        alpha = self.softmax(att)  # (batch_size, num_pixels)
        
        # Create the context vector (weighted sum of encoder features)
        attention_weighted_encoding = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (batch_size, encoder_dim)
        
        return attention_weighted_encoding, alpha

# --- UPDATED: DecoderRNN with Attention ---
class DecoderRNN(nn.Module):
    """
    Decoder model with an attention mechanism.
    """
    def __init__(self, embed_size, hidden_size, vocab_size, num_layers, encoder_dim=512, attention_dim=512):
        super(DecoderRNN, self).__init__()
        self.encoder_dim = encoder_dim
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.num_layers = num_layers

        # --- New Attention Layer ---
        self.attention = Attention(encoder_dim, hidden_size, attention_dim)
        
        self.embedding = nn.Embedding(vocab_size, embed_size)
        
        # LSTM input now includes the character embedding and the attention-weighted encoding
        self.lstm = nn.LSTMCell(embed_size + encoder_dim, hidden_size)
        
        # A layer to create the initial hidden state for the LSTM
        self.init_h = nn.Linear(encoder_dim, hidden_size)
        self.init_c = nn.Linear(encoder_dim, hidden_size)

        # Final linear layer to produce scores for each character
        self.fcn = nn.Linear(hidden_size, vocab_size)

    def init_hidden_state(self, encoder_out):
        """Creates the initial hidden and cell state for the decoder."""
        mean_encoder_out = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder_out)  # (batch_size, decoder_dim)
        c = self.init_c(mean_encoder_out)
        return h, c

    def forward(self, features, captions, lengths):
        batch_size = features.size(0)
        vocab_size = self.vocab_size

        # Create tensors to hold the predictions
        predictions = torch.zeros(batch_size, max(lengths), vocab_size).to(features.device)
        
        # Embed the captions
        embeddings = self.embedding(captions)

        # Initialize LSTM state
        h, c = self.init_hidden_state(features)

        # The first input to the LSTM is the <start> token
        for t in range(max(lengths)):
            # Get the batch size for this time step (handles the last batch if it's smaller)
            batch_size_t = sum([l > t for l in lengths])
            
            # Calculate the context vector using attention
            attention_weighted_encoding, alpha = self.attention(features[:batch_size_t], h[:batch_size_t])

            # Prepare LSTM input: concatenated embedding and context vector
            lstm_input = torch.cat((embeddings[:batch_size_t, t, :], attention_weighted_encoding), dim=1)

            # Run through LSTM cell
            h, c = self.lstm(lstm_input, (h[:batch_size_t], c[:batch_size_t]))

            # Get final scores
            preds = self.fcn(h)
            predictions[:batch_size_t, t, :] = preds
        
        # We need to pack the predictions to match the training script's loss calculation
        packed_predictions = nn.utils.rnn.pack_padded_sequence(predictions, lengths, batch_first=True, enforce_sorted=False).data
        
        return packed_predictions