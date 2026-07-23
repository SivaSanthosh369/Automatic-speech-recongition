import torch
import torchaudio
import torchaudio.transforms as T

class FeatureExtractor:
    def __init__(self, sample_rate=16000, n_mels=80, n_fft=400, hop_length=160):
        self.sample_rate = sample_rate
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            win_length=n_fft,
            hop_length=hop_length,
            n_mels=n_mels
        )

    def extract(self, audio_path: str) -> torch.Tensor:
        waveform, sr = torchaudio.load(audio_path)
        
        # Resample if sample rate doesn't match
        if sr != self.sample_rate:
            resampler = T.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
            
        # Convert stereo to mono
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # Feature shape: (Batch, n_mels, time)
        spectrogram = self.mel_spectrogram(waveform)
        
        # Log-mel spectrogram for numerical stability
        log_mel_spectrogram = torch.log(spectrogram + 1e-9)
        return log_mel_spectrogram