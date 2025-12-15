# MIREX Music Emotion Classification

**Kaggle Notebook:** [https://www.kaggle.com/code/josuasinagaf/mml-k4-mirex-music-emotion-classification](https://www.kaggle.com/code/josuasinagaf/mml-k4-mirex-music-emotion-classification)

## Project Overview

This project implements a multimodal deep learning system for music emotion classification using the MIREX emotion dataset. The system leverages three modalities: audio, lyrics, and MIDI to classify music into five emotional clusters.

## Dataset

**Source:** [Multimodal MIREX Emotion Dataset](https://www.kaggle.com/datasets/imsparsh/multimodal-mirex-emotion-dataset)

The dataset contains 903 songs with the following modalities:

-   Audio files (MP3 format)
-   Lyrics (text files)
-   MIDI files (musical instrument data)
-   Emotion labels (5 clusters)

## Experimental Iterations

### 01-preliminary-experiment.ipynb

**Feature Extraction:**

-   Audio: 128-band log-mel spectrogram with zero crossing rate, min-max normalization, 29 seconds duration
-   Lyrics: DistilBERT token IDs without fine-tuning encoder
-   MIDI: 128-pitch piano roll at 50 Hz sampling rate

**Model Architecture:**

-   Audio: ResNet18 pretrained on ImageNet (1-channel input)
-   Lyrics: DistilBERT encoder (frozen)
-   MIDI: 2-layer Bidirectional GRU (hidden size 128)
-   Fusion: Decision-level weighted averaging (audio 0.4, lyrics 0.3, MIDI 0.3)

**Training Configuration:**

-   Optimizer: AdamW
-   Learning rate: 5e-5
-   Weight decay: 1e-2
-   Batch size: 16
-   Max epochs: 40

### 02-CQT-EfficientNetB0-MidiChroma.ipynb

**Feature Extraction:**

-   Audio: CQT spectrogram
-   Lyrics: DistilBERT token IDs (max length 256)
-   MIDI: 12-key chroma features

**Model Architecture:**

-   Audio: EfficientNet-B0 pretrained with GRU (CRNN)
-   Lyrics: DistilBERT pretrained, fine-tune last layer
-   MIDI: 2-layer BiGRU (hidden size 64)
-   Fusion: Late fusion weighted averaging (audio 0.5, lyrics 0.3, MIDI 0.2)

**Training Configuration:**

-   Optimizer: Adam
-   Audio: lr 1e-3, 24 epochs
-   Lyrics: lr 1e-5, 32 epochs
-   MIDI: lr 1e-3, 16 epochs
-   No scheduler used
-   Early stopping enabled

### 03-melSpec-EfficientNetB0-MidiCNN.ipynb

**Feature Extraction:**

-   Audio: 1024-band log-mel spectrogram, 20 seconds duration, min-max normalization
-   Augmentation: noise injection, SpecAugment
-   Lyrics: DistilBERT token IDs (max length 256) with word dropout augmentation
-   MIDI: 128-pitch piano roll at 20 Hz, velocity normalization
-   Augmentation: time warping, note dropout

**Model Architecture:**

-   Audio: EfficientNet-B0 pretrained as CNN backbone
-   Lyrics: DistilBERT encoder
-   MIDI: GRU-based sequence model
-   Fusion: Late fusion decision-level evaluation per modality

**Training Configuration:**

-   Optimizer: AdamW
-   Scheduler: OneCycleLR
-   Regularization: MixUp (audio/MIDI), label smoothing 0.1
-   Precision: Mixed precision (autocast, GradScaler)
-   Audio: lr 1e-4, batch size 8, 24 epochs
-   Lyrics: lr 1e-4, batch size 8, no MixUp
-   MIDI: lr 1e-4, batch size 8, 24 epochs
-   Data split: 80% train, 20% validation (stratified)

## Key Components

### Data Loading and Preprocessing

-   Custom dataset class for multimodal data loading
-   Label parsing from .bat file using regex pattern matching
-   Support for missing modality files with zero-padding fallback
-   Caching mechanism for faster data access

### Model Training

-   Individual training per modality
-   Mixed precision training for efficiency
-   Learning rate scheduling
-   Early stopping based on validation loss
-   Model checkpointing for best performance

### Evaluation

-   Classification report with precision, recall, F1-score
-   Confusion matrix visualization
-   Per-modality performance analysis
-   Late fusion ensemble evaluation

## Repository Structure

```
.
├── 01-preliminary-experiment.ipynb       # Initial baseline experiment
├── 02-CQT-EfficientNetB0-MidiChroma.ipynb  # CQT and chroma-based approach
├── 03-melSpec-EfficientNetB0-MidiCNN.ipynb # Final optimized model
└── README.md                             # This file
```

## Dependencies

-   PyTorch
-   TorchVision
-   Transformers (Hugging Face)
-   Librosa
-   Pretty MIDI
-   nnAudio
-   Scikit-learn
-   Pandas
-   NumPy
-   Matplotlib
-   Seaborn
-   KaggleHub

## Installation

```bash
pip install -q librosa transformers pretty_midi wordcloud lion-pytorch kagglehub textblob nnAudio
```

## Usage

1. Download the dataset via KaggleHub
2. Open the desired notebook experiment
3. Run cells sequentially
4. Trained models are saved as .pth files
5. Evaluation results are displayed with metrics and visualizations

## Results

The final model (03-melSpec-EfficientNetB0-MidiCNN) achieves improved performance through:

-   Enhanced feature extraction with higher resolution mel spectrograms
-   Advanced data augmentation techniques
-   Optimized training procedures with mixed precision
-   Strategic fusion of multimodal predictions

Detailed performance metrics are available in the respective notebook outputs.
