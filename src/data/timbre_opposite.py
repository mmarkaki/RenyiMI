#!/usr/bin/env python3
"""
Data loader for timbre embeddings with opposite configuration.
This setup treats emotion as utility (public) and speaker as privacy (private).
"""

import numpy as np
import torch
from pathlib import Path
from typing import Optional

from .utils import TexShapeDataset


class TimbreOppositeDataset(TexShapeDataset):
    """Timbre Dataset with opposite utility-privacy configuration"""
    def __init__(
        self,
        embeddings: torch.Tensor,
        label1: torch.Tensor,  # emotion labels (utility/public)
        label2: torch.Tensor,  # speaker labels (privacy/private)
    ):
        super().__init__(embeddings=embeddings, label1=label1, label2=label2)


def load_timbre_opposite(
    embeddings_path: Path,
    emotion_labels_path: Path,
    speaker_labels_path: Path,
    transform: Optional[callable] = None,
) -> TimbreOppositeDataset:
    """Load timbre dataset with emotion as utility and speaker as privacy."""
    embeddings = np.load(embeddings_path)
    emotion_labels = np.load(emotion_labels_path)
    speaker_labels = np.load(speaker_labels_path)
    
    # Convert to tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
    speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
    
    return TimbreOppositeDataset(
        embeddings=embeddings,
        label1=emotion_labels,  # emotion as utility (public)
        label2=speaker_labels,  # speaker as privacy (private)
    )


def make_timbre_opposite_dataset(
    data_loc: Path,
    device: torch.device,
) -> tuple[TimbreOppositeDataset, TimbreOppositeDataset]:
    """Create timbre dataset with opposite configuration from raw data."""
    processed_data_path = data_loc / "processed"
    processed_data_path.mkdir(parents=True, exist_ok=True)
    
    # Check if processed data already exists
    train_embeddings_path = processed_data_path / "train_embeddings.pt"
    train_label1_path = processed_data_path / "train_label1.pt"
    train_label2_path = processed_data_path / "train_label2.pt"
    
    if train_embeddings_path.exists():
        print("Loading preprocessed timbre opposite data...")
        train_embeddings = torch.load(train_embeddings_path)
        train_emotions = torch.load(train_label1_path)
        train_speakers = torch.load(train_label2_path)
        
        train_dataset = TimbreOppositeDataset(
            embeddings=train_embeddings,
            label1=train_emotions,  # emotion as utility (public)
            label2=train_speakers,  # speaker as privacy (private)
        )
        
        # Use same data for validation
        validation_dataset = train_dataset
        
        return train_dataset, validation_dataset
    
    # Load raw data
    embeddings_path = data_loc / "facodec_embeddings.npy"
    emotion_labels_path = data_loc / "emotion_labels.npy"
    speaker_labels_path = data_loc / "speaker_labels.npy"
    
    embeddings = np.load(embeddings_path)
    emotion_labels = np.load(emotion_labels_path)
    speaker_labels = np.load(speaker_labels_path)
    
    print(f"Loaded {len(embeddings)} timbre embeddings (opposite config)")
    print(f"Timbre embedding shape: {embeddings.shape}")
    print(f"Emotion labels: {np.unique(emotion_labels)}")
    print(f"Speaker labels: {np.unique(speaker_labels)}")
    
    # Convert to tensors
    embeddings = torch.tensor(embeddings, dtype=torch.float32)
    emotion_labels = torch.tensor(emotion_labels, dtype=torch.long)
    speaker_labels = torch.tensor(speaker_labels, dtype=torch.long)
    
    # For now, use all data for training (no train/val split)
    train_embeddings = embeddings
    train_emotions = emotion_labels
    train_speakers = speaker_labels
    
    # Save processed data
    torch.save(train_embeddings, train_embeddings_path)
    torch.save(train_emotions, train_label1_path)
    torch.save(train_speakers, train_label2_path)
    
    train_dataset = TimbreOppositeDataset(
        embeddings=train_embeddings,
        label1=train_emotions,  # emotion as utility (public)
        label2=train_speakers,  # speaker as privacy (private)
    )
    
    # Use same data for validation
    validation_dataset = train_dataset
    
    return train_dataset, validation_dataset 