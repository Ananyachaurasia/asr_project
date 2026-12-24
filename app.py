import gc
import glob
import os
import gradio as gr
import torch

from inference import load_asr_model, transcribe

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(__file__), "final_model", "asr_model.pt"),
)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model artifact not found: {MODEL_PATH}")

ASR_MODEL, METADATA, ARTIFACT = load_asr_model(MODEL_PATH, DEVICE)
NORM_STATS = ARTIFACT.get("norm_stats")

# Apply dynamic INT8 quantization on CPU to reduce RAM usage for Render's 512 MB tier
if DEVICE.type == "cpu":
    ASR_MODEL = torch.ao.quantization.quantize_dynamic(
        ASR_MODEL, {torch.nn.Linear, torch.nn.GRU}, dtype=torch.qint8
    )
    gc.collect()


def transcribe_audio(audio_filepath):
    if audio_filepath is None:
        return "Please upload an audio file or record your voice."
    try:
        return transcribe(audio_filepath, ASR_MODEL, DEVICE, norm_stats=NORM_STATS)
    except Exception as e:
        return f"Transcription error: {str(e)}"


examples_dir = os.path.join(os.path.dirname(__file__), "examples")
example_files = (
    glob.glob(os.path.join(examples_dir, "*.flac"))
    + glob.glob(os.path.join(examples_dir, "*.wav"))
)[:2]
examples = [[p] for p in example_files] if example_files else None

iface = gr.Interface(
    fn=transcribe_audio,
    inputs=gr.Audio(
        sources=["upload", "microphone"],
        type="filepath",
        label="Upload Audio File or Record from Microphone",
    ),
    outputs=gr.Textbox(
        label="Transcription",
        placeholder="The transcribed text will appear here...",
        lines=3,
    ),
    title="Automatic Speech Recognition (ASR) Demo",
    description="End-to-end CNN-BiGRU-CTC ASR model trained on LibriSpeech train-clean-100.",
    examples=examples,
    flagging_mode="never",
)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    iface.launch(server_name="0.0.0.0", server_port=port)
