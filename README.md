# End-to-End Automatic Speech Recognition (ASR) with CNN-BiGRU-CTC

An end-to-end Deep Learning Automatic Speech Recognition (ASR) pipeline built in PyTorch using a **CNN + Bidirectional GRU + CTC Loss** architecture, trained on **LibriSpeech (`train-clean-100`)**, benchmarked against **OpenAI Whisper (`whisper-small`)**, optimized with **Dynamic INT8 Quantization**, and served via **Gradio**.

---

## Key Highlights & Engineering Rigor

- **Strict Speaker Isolation:** Trained on `train-clean-100` (251 speakers, 28,539 utterances), validated on `dev-clean` (40 disjoint speakers, 2,703 utterances), and evaluated on `test-clean` (40 disjoint speakers, 2,620 utterances).
- **Zero Data Leakage Normalization:** Log-Mel Spectrogram `mean` and `std` are computed **strictly on `train-clean-100`** (36.2M frames) and bundled inside `best_model.pth` for consistent validation, testing, and inference.
- **Length Masking in BiGRU:** Uses `pack_padded_sequence` / `pad_packed_sequence` inside `SpeechRecognitionModel` so the recurrent layers never process trailing zero-padding.
- **Regularization & Stability:** SpecAugment (training only), `Dropout(0.2)`, `ReduceLROnPlateau` scheduling, AMP mixed precision (with `float32` `CTCLoss`), and early stopping (`patience=5`).
- **Deployment Ready:** Dynamic INT8 quantization reduces model size by **~75%** (`93.33 MB` → `23.50 MB`) and achieves **0.039 Real-Time Factor (RTF)** on CPU.

---

## Results Summary

| Model / Setup | Dataset | CER | WER | Notes |
| :--- | :--- | :---: | :---: | :--- |
| **CNN-BiGRU-CTC (Greedy)** | `dev-clean` (Epoch 20) | 6.98% | 21.86% | Best checkpoint |
| **CNN-BiGRU-CTC (Greedy)** | `test-clean` (2,620 samples) | **7.13%** | **22.24%** | Held-out evaluation |
| **Whisper-small (Zero-Shot)** | `test-clean` (100 samples) | 1.02% | 2.81% | Foundation model benchmark |

### CPU Deployment Benchmark (Dynamic INT8 Quantization)
Evaluated on a 10.44s `test-clean` utterance:

| Precision | Artifact Size | CPU Latency | Real-Time Factor (RTF) |
| :--- | :---: | :---: | :---: |
| **FP32 CPU** | 93.33 MB | 0.763s | 0.073 |
| **INT8 CPU** | **23.50 MB** | **0.407s** | **0.039** |

---

## Project Structure

```text
├── audio_processor.py      # Log-Mel Spectrogram extraction, normalization & SpecAugment
├── compute_norm_stats.py   # Computes train-only mean/std statistics (.npz)
├── text_utils.py           # 29-token character vocabulary & whitespace-safe text cleaning
├── data.py                 # SpeechDataset & DataCollatorCTC
├── model.py                # SpeechRecognitionModel (3x CNN + 5x BiGRU with pack_padded_sequence)
├── decoder.py              # Greedy CTC decoder
├── train.py                # AMP training loop, ReduceLROnPlateau, TensorBoard & checkpointing
├── evaluate.py             # Held-out test-clean evaluation & error_analysis.log generation
├── export_model.py         # Model export utility
├── inference.py            # Standalone audio transcription helper
├── app.py                  # Gradio web interface for live inference
└── asr_requirements.txt    # Frozen environment dependencies
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r asr_requirements.txt
```

### 2. Compute Training Normalization Stats
```bash
python compute_norm_stats.py
```

### 3. Evaluate on Held-Out `test-clean`
```bash
python evaluate.py \
  --checkpoint /kaggle/working/asr_checkpoints/best_model.pth \
  --test_manifest /kaggle/working/data/test_clean_manifest.csv
```

### 4. Launch Gradio Demo
```bash
python app.py
```

---

## Future Improvements
- **CTC Beam Search + KenLM:** Integrate an external 3-gram/4-gram n-gram language model (`pyctcdecode` + `kenlm`) to resolve phonetic ambiguities.
- **Domain Fine-Tuning:** Apply LoRA/PEFT fine-tuning on `openai/whisper-small` for domain-specific terminology.
