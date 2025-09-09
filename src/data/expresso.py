"""
Module to load the Expresso dataset and preprocess it.
"""

from pathlib import Path
from typing import Tuple, List
import os

import torch
import numpy as np

from src.data.utils import TexShapeDataset


class ExpressoDataset(TexShapeDataset):
    """Expresso Dataset with FACodec embeddings"""

    def __init__(
        self,
        embeddings: torch.Tensor,
        label1: torch.Tensor,
        label2: torch.Tensor,
    ):
        super().__init__(embeddings=embeddings, label1=label1, label2=label2)

    def __getitem__(
        self, idx: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.embeddings[idx],
            self.label1[idx],
            self.label2[idx],
        )


def load_expresso(
    *,
    data_loc: Path,
    device: torch.device,
) -> Tuple[TexShapeDataset, TexShapeDataset]:
    """
    Function to load the Expresso dataset from FACodec embeddings.
    
    Args:
        data_loc: The path to the Expresso dataset root directory
        device: The device to use for loading the data
        
    Returns:
        A tuple containing the train and validation datasets
    """
    # Check if processed data exists, if not create it
    processed_data_path = data_loc / "processed"
    if not processed_data_path.exists() or not list(processed_data_path.iterdir()):
        make_expresso_dataset(
            data_loc=data_loc,
            processed_data_path=processed_data_path,
            device=device,
        )

    # Load processed data
    train_embeddings = torch.load(processed_data_path / "train_embeddings.pt")
    train_label1 = torch.load(processed_data_path / "train_label1.pt")
    train_label2 = torch.load(processed_data_path / "train_label2.pt")
    
    validation_embeddings = torch.load(processed_data_path / "validation_embeddings.pt")
    validation_label1 = torch.load(processed_data_path / "validation_label1.pt")
    validation_label2 = torch.load(processed_data_path / "validation_label2.pt")

    train_dataset = ExpressoDataset(
        embeddings=train_embeddings,
        label1=train_label1,
        label2=train_label2,
    )

    validation_dataset = ExpressoDataset(
        embeddings=validation_embeddings,
        label1=validation_label1,
        label2=validation_label2,
    )

    return train_dataset, validation_dataset


def make_expresso_dataset(
    data_loc: Path,
    processed_data_path: Path,
    device: torch.device,
) -> None:
    """
    Function to create the embeddings, labels and save them to disk.
    
    Args:
        data_loc: The path to the Expresso dataset root directory
        processed_data_path: The path to save processed data
        device: The device to use for loading the data
    """
    print("Creating Expresso dataset from FACodec embeddings...")
    
    # Create processed data directory
    processed_data_path.mkdir(parents=True, exist_ok=True)
    
    # Define emotion and speaker mappings based on your configuration
    emotion_mapping = {
        'confused': 0, 'default': 1, 'happy': 2
    }
    
    # Collect all embeddings and labels
    all_embeddings = []
    all_emotions = []
    all_speakers = []
    
    # Walk through the directory structure: Plaachtaa/FAcodec/emov2/{speaker}/{emotion}/base/...
    for speaker_dir in data_loc.iterdir():
        if speaker_dir.is_dir() and speaker_dir.name != "processed":
            speaker_id = speaker_dir.name
            
            for emotion_dir in speaker_dir.iterdir():
                if emotion_dir.is_dir() and emotion_dir.name in emotion_mapping:
                    emotion = emotion_dir.name
                    base_dir = emotion_dir / "base"
                    
                    if base_dir.exists():
                        # Look for FACodec embedding files (typically .npy or .pt files)
                        for file_path in base_dir.rglob("*.npy"):
                            try:
                                # Load embedding
                                embedding = np.load(file_path)
                                if embedding.ndim == 1:
                                    embedding = embedding.reshape(1, -1)
                                
                                all_embeddings.append(embedding)
                                all_emotions.append(emotion_mapping[emotion])
                                all_speakers.append(speaker_id)
                                
                            except Exception as e:
                                print(f"Error loading {file_path}: {e}")
                                continue
                        
                        # Also check for .pt files
                        for file_path in base_dir.rglob("*.pt"):
                            try:
                                # Load embedding
                                embedding = torch.load(file_path, map_location='cpu')
                                if isinstance(embedding, torch.Tensor):
                                    embedding = embedding.numpy()
                                if embedding.ndim == 1:
                                    embedding = embedding.reshape(1, -1)
                                
                                all_embeddings.append(embedding)
                                all_emotions.append(emotion_mapping[emotion])
                                all_speakers.append(speaker_id)
                                
                            except Exception as e:
                                print(f"Error loading {file_path}: {e}")
                                continue
    
    if not all_embeddings:
        raise ValueError("No embeddings found in the specified directory structure")
    
    # Convert to numpy arrays
    all_embeddings = np.vstack(all_embeddings)
    all_emotions = np.array(all_emotions)
    all_speakers = np.array(all_speakers)
    
    # Create speaker mapping
    unique_speakers = np.unique(all_speakers)
    speaker_mapping = {speaker: idx for idx, speaker in enumerate(unique_speakers)}
    all_speakers_encoded = np.array([speaker_mapping[s] for s in all_speakers])
    
    print(f"Loaded {len(all_embeddings)} samples")
    print(f"Embedding shape: {all_embeddings.shape}")
    print(f"Number of emotions: {len(emotion_mapping)}")
    print(f"Number of speakers: {len(unique_speakers)}")
    
    # Split into train and validation (80/20 split)
    num_samples = len(all_embeddings)
    train_size = int(0.8 * num_samples)
    
    # Random permutation for splitting
    indices = np.random.permutation(num_samples)
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    # Split data
    train_embeddings = torch.tensor(all_embeddings[train_indices], dtype=torch.float32)
    train_emotions = torch.tensor(all_emotions[train_indices], dtype=torch.long)
    train_speakers = torch.tensor(all_speakers_encoded[train_indices], dtype=torch.long)
    
    val_embeddings = torch.tensor(all_embeddings[val_indices], dtype=torch.float32)
    val_emotions = torch.tensor(all_emotions[val_indices], dtype=torch.long)
    val_speakers = torch.tensor(all_speakers_encoded[val_indices], dtype=torch.long)
    
    # Save processed data (speaker as public label, emotion as private label)
    torch.save(train_embeddings, processed_data_path / "train_embeddings.pt")
    torch.save(train_speakers, processed_data_path / "train_label1.pt")  # speaker as public label
    torch.save(train_emotions, processed_data_path / "train_label2.pt")  # emotion as private label
    
    torch.save(val_embeddings, processed_data_path / "validation_embeddings.pt")
    torch.save(val_speakers, processed_data_path / "validation_label1.pt")  # speaker as public label
    torch.save(val_emotions, processed_data_path / "validation_label2.pt")  # emotion as private label
    
    # Save mappings for reference
    import json
    with open(processed_data_path / "mappings.json", 'w') as f:
        json.dump({
            'emotion_mapping': emotion_mapping,
            'speaker_mapping': {str(k): v for k, v in speaker_mapping.items()}
        }, f, indent=2)
    
    print(f"Processed data saved to {processed_data_path}")
    print(f"Train samples: {len(train_embeddings)}")
    print(f"Validation samples: {len(val_embeddings)}") 