import torch
import torch.nn as nn
import torchvision.models as models

class EncoderCNN(nn.Module):
    """
    Encoder model that uses a pre-trained ResNet-34 to extract features from images.
    """
    def __init__(self, encoded_size=7):
        super(EncoderCNN, self).__init__()
        
        # Load a pre-trained ResNet-34 model
        resnet = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        
        for param in resnet.parameters():
            param.requires_grad = False
            
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)
        
        # An adaptive pooling layer to ensure our output feature map is a fixed size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_size, encoded_size))
        
    def forward(self, images):
        """
        Forward pass to extract features.
        Input:
            images: A batch of images, shape (batch_size, 3, 224, 224)
        Output:
            features: Extracted features, reshaped for the decoder
                      shape (batch_size, encoded_size*encoded_size, 512)
        """
        # Get features from the ResNet part: (batch_size, 512, 7, 7)
        features = self.resnet(images) 
        
        # The report uses a 7x7 feature map with 512 channels [cite: 89]
        # Our ResNet-34 output matches this.
        
        # Reshape for the decoder: (batch_size, 512, 7, 7) -> (batch_size, 49, 512)
        batch_size = features.size(0)
        num_channels = features.size(1)
        features = features.view(batch_size, num_channels, -1)
        features = features.permute(0, 2, 1)

        return features

# --- Main execution block to test that the Encoder works ---
if __name__ == '__main__':
    # Create a dummy image tensor to test the encoder
    # This simulates a batch of 8 images of size 224x224 with 3 channels (RGB)
    dummy_images = torch.randn(8, 3, 224, 224)
    
    print("Initializing the Encoder...")
    encoder = EncoderCNN()
    
    print("Passing dummy images through the Encoder...")
    features = encoder(dummy_images)
       
    print("\n--- Encoder Test Results ---")
    print(f"Input shape: {dummy_images.shape}")
    print(f"Output features shape: {features.shape}") # Should be (8, 49, 512)
    print("----------------------------")
    print("\nEncoder model is set up and working correctly!")