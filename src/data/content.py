import os
import numpy as np
import torch
from pathlib import Path
from .utils import TexShapeDataset


class ContentDataset(TexShapeDataset):
    """Dataset for content embeddings from FACodec."""
    
    def __init__(self, embeddings, label1, label2, transform=None):
        super().__init__(embeddings, label1, label2)
        self.transform = transform
    
    def __getitem__(self, idx):
        embedding = self.embeddings[idx]
        label1 = self.label1[idx]
        label2 = self.label2[idx]
        
        if self.transform:
            embedding = self.transform(embedding)
        
        return embedding, label1, label2


def make_content_dataset(embeddings_path, label1_path, label2_path, save_dir):
    """Create and save content dataset."""
    print("Loading content embeddings...")
    
    embeddings = np.load(embeddings_path)
    label1 = np.load(label1_path)  # speaker labels
    label2 = np.load(label2_path)  # emotion labels
    
    print(f"Content embeddings shape: {embeddings.shape}")
    print(f"Speaker labels shape: {label1.shape}")
    print(f"Emotion labels shape: {label2.shape}")
    
    # Save processed data
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    np.save(save_dir / "content_embeddings.npy", embeddings)
    np.save(save_dir / "content_label1.npy", label1)
    np.save(save_dir / "content_label2.npy", label2)
    
    print(f"Content dataset saved to {save_dir}")
    
    return embeddings, label1, label2


def load_content(embeddings_path, label1_path, label2_path, transform=None):
    """Load content dataset."""
    embeddings = np.load(embeddings_path)
    label1 = np.load(label1_path)
    label2 = np.load(label2_path)
    
    # Convert to tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    label1 = torch.tensor(label1, dtype=torch.long)
    label2 = torch.tensor(label2, dtype=torch.long)
    
    return ContentDataset(embeddings, label1, label2, transform) 