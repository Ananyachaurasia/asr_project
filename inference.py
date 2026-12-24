import argparse
import os
import numpy as np
import torch

from audio_processor import process_audio
from decoder import greedy_decode
from model import SpeechRecognitionModel


def load_asr_model(model_path, device):
    artifact = torch.load(model_path, map_location=device, weights_only=True)
    hparams = artifact["hparams"]

    model = SpeechRecognitionModel(
        n_cnn_layers=hparams["n_cnn_layers"],
        n_rnn_layers=hparams["n_rnn_layers"],
        rnn_dim=hparams["rnn_dim"],
        n_class=hparams["n_class"],
        n_feats=hparams["n_feats"],
        stride=hparams["stride"],
        dropout=hparams["dropout"],
    ).to(device)
    model.load_state_dict(artifact["state_dict"])
    model.eval()
    return model, artifact["metadata"], artifact


def transcribe(
    audio_path: str,
    model: torch.nn.Module,
    device: torch.device,
    norm_stats: dict = None,
) -> str:
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    mean = np.asarray(norm_stats["mean"], dtype=np.float32) if norm_stats else None
    std = np.asarray(norm_stats["std"], dtype=np.float32) if norm_stats else None

    spectrogram = process_audio(audio_path, mean=mean, std=std)
    if spectrogram is None:
        raise ValueError(f"Audio preprocessing failed for: {audio_path}")

    spec_tensor = torch.as_tensor(spectrogram, dtype=torch.float32)
    input_lengths = torch.tensor([spec_tensor.shape[1]], dtype=torch.long)
    input_tensor = spec_tensor.unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        logits = model(input_tensor, input_lengths)
        output_lengths = model.get_output_lengths(input_lengths)

    return greedy_decode(logits.cpu(), output_lengths=output_lengths)[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="/kaggle/working/final_model/asr_model.pt")
    parser.add_argument("--audio_file", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata, artifact = load_asr_model(args.model_path, device)
    text = transcribe(args.audio_file, model, device, norm_stats=artifact.get("norm_stats"))
    print("Transcription:", text)
