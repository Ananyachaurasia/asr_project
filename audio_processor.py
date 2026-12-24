import librosa
import numpy as np

TARGET_SAMPLE_RATE = 16000
N_FFT = 512
HOP_LENGTH = 160
WIN_LENGTH = 512
N_MELS = 80


def load_audio(file_path: str):
    try:
        waveform, _ = librosa.load(
            file_path,
            sr=TARGET_SAMPLE_RATE,
            mono=True
        )
        return waveform.astype(np.float32)
    except Exception as e:
        print(f"Error loading audio {file_path}: {e}")
        return None


def compute_spectrogram(waveform: np.ndarray) -> np.ndarray:
    stft = librosa.stft(
        waveform,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH
    )
    return np.abs(stft).astype(np.float32)


def compute_mel_spectrogram(spectrogram: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        S=spectrogram ** 2,
        sr=TARGET_SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )
    return mel.astype(np.float32)


def compute_log_mel_spectrogram(mel: np.ndarray) -> np.ndarray:
    return librosa.power_to_db(
        mel,
        ref=np.max,
        top_db=80.0
    ).astype(np.float32)


def normalize_spectrogram(log_mel_spec: np.ndarray, mean, std) -> np.ndarray:
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(N_MELS, 1)
    std_arr = np.asarray(std, dtype=np.float32).reshape(N_MELS, 1)
    safe_std = np.maximum(std_arr, 1e-6)
    return ((log_mel_spec - mean_arr) / safe_std).astype(np.float32)


def load_norm_stats(stats_path: str):
    stats = np.load(stats_path)
    return stats["mean"].astype(np.float32), stats["std"].astype(np.float32)


def spec_augment(
    spec: np.ndarray,
    freq_mask_param: int = 15,
    time_mask_param: int = 35,
    num_freq_masks: int = 2,
    num_time_masks: int = 2,
    mask_value: float = 0.0
) -> np.ndarray:
    # Apply SpecAugment (frequency & time masking) on a normalized spectrogram (N_MELS, T).
    # mask_value=0.0 corresponds to the dataset mean after normalization.
    augmented = spec.copy()
    num_mels, num_frames = augmented.shape

    for _ in range(num_freq_masks):
        f = np.random.randint(0, min(freq_mask_param, num_mels) + 1)
        if f > 0 and num_mels - f > 0:
            f0 = np.random.randint(0, num_mels - f + 1)
            augmented[f0:f0 + f, :] = mask_value

    max_time = min(time_mask_param, max(1, num_frames // 5))
    for _ in range(num_time_masks):
        t = np.random.randint(0, max_time + 1)
        if t > 0 and num_frames - t > 0:
            t0 = np.random.randint(0, num_frames - t + 1)
            augmented[:, t0:t0 + t] = mask_value

    return augmented


def process_audio(file_path: str, mean=None, std=None):
    waveform = load_audio(file_path)
    if waveform is None or len(waveform) == 0:
        return None

    spectrogram = compute_spectrogram(waveform)
    mel = compute_mel_spectrogram(spectrogram)
    log_mel = compute_log_mel_spectrogram(mel)

    if mean is not None and std is not None:
        log_mel = normalize_spectrogram(log_mel, mean, std)

    return log_mel
