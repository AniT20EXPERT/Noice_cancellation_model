# Audio Denoiser: Speech-Noise Separation with U-Net

This project implements a deep learning-based audio separation tool designed to remove ambient noise (hospital sounds, city noise, etc.) from speech recordings using a 2D U-Net architecture applied to spectrograms.

## 🚀 Project Overview
The model operates in the frequency domain using the Short-Time Fourier Transform (STFT). It is trained to predict an **Ideal Ratio Mask (IRM)** which, when multiplied by the noisy spectrogram, extracts the clean speech component.

### Key Features
- **Architecture:** 2D U-Net (Encoder-Decoder with Skip Connections).
- **Data Augmentation:** Dynamic mixing of speech and noise at runtime.
- **Input:** Log-scaled Magnitude Spectrograms.
- **Output:** Predicted mask applied to the original phase for reconstruction via Inverse STFT (iSTFT).

## 📊 Datasets Used
- **Speech:** [LJ Speech Dataset](https://keithito.com/LJ-Speech-Dataset/) - 13,100 short audio clips of a single speaker.
- **Noise:** 
    - [Hospital Ambient Noise](https://www.kaggle.com/datasets/nafin59/hospital-ambient-noise)
    - [General Ambient Noise](https://www.kaggle.com/datasets/solorzano/ambient-noise)

## 🛠️ Installation

```bash
pip install torch torchaudio datasets kagglehub
```

## 🏗️ Model Architecture
The model consists of an encoder that compresses the spectrogram into a bottleneck representation and a decoder that reconstructs the mask. Skip connections help preserve high-frequency details lost during downsampling.

## 📈 Training
The training script includes:
- Automatic resampling to 16kHz and mono conversion.
- Dynamic noise mixing with normalization.
- Emergency checkpointing (saves progress on `KeyboardInterrupt`).
- MSE Loss calculation against the Ideal Ratio Mask.

## 🎧 Inference
To clean an audio file, use the `process_test_file` function which:
1. Loads the saved `.pth` weights.
2. Computes the STFT of the noisy file.
3. Passes the magnitude through the U-Net.
4. Reconstructs the audio using the predicted mask and original phase.

## 📝 License
This project is for educational purposes. Please refer to the original dataset owners for their respective licenses.
