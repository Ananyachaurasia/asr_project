import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class SpeechRecognitionModel(nn.Module):
    # DeepSpeech2-style CNN + Bidirectional GRU + CTC model
    # with length-aware BiGRU packing to prevent padding leakage.

    def __init__(
        self,
        n_cnn_layers=3,
        n_rnn_layers=5,
        rnn_dim=512,
        n_class=29,
        n_feats=80,
        stride=2,
        dropout=0.2
    ):
        super().__init__()
        self.n_cnn_layers = n_cnn_layers
        self.n_rnn_layers = n_rnn_layers
        self.rnn_dim = rnn_dim
        self.n_class = n_class
        self.n_feats = n_feats
        self.stride = stride
        self.dropout = dropout

        cnn_layers = []
        in_channels = 1
        out_channels = 32

        for i in range(n_cnn_layers):
            current_stride = stride if i == 0 else 1
            cnn_layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    stride=current_stride,
                    padding=1
                ),
                nn.BatchNorm2d(out_channels),
                nn.ReLU()
            ])
            in_channels = out_channels

        self.cnn = nn.Sequential(*cnn_layers)

        cnn_freq_size = (n_feats + stride - 1) // stride
        rnn_input_size = out_channels * cnn_freq_size

        self.rnn = nn.GRU(
            input_size=rnn_input_size,
            hidden_size=rnn_dim,
            num_layers=n_rnn_layers,
            batch_first=True,
            dropout=dropout if n_rnn_layers > 1 else 0.0,
            bidirectional=True
        )

        self.layer_norm = nn.LayerNorm(rnn_dim * 2)
        self.activation = nn.GELU()
        self.dropout_layer = nn.Dropout(p=dropout)
        self.fc = nn.Linear(rnn_dim * 2, n_class)

    def get_output_lengths(self, input_lengths: torch.Tensor) -> torch.Tensor:
        return (input_lengths + self.stride - 1) // self.stride

    def forward(self, x: torch.Tensor, input_lengths: torch.Tensor = None) -> torch.Tensor:
        # x: (Batch, n_feats, Time)
        x = x.unsqueeze(1)
        x = self.cnn(x)

        x = x.permute(0, 3, 1, 2).contiguous()
        batch_size, time_steps, channels, frequency = x.shape
        x = x.view(batch_size, time_steps, channels * frequency)

        if input_lengths is not None:
            output_lengths = self.get_output_lengths(input_lengths).clamp(min=1, max=time_steps).cpu()
            packed = pack_padded_sequence(
                x, output_lengths, batch_first=True, enforce_sorted=False
            )
            packed_out, _ = self.rnn(packed)
            x, _ = pad_packed_sequence(
                packed_out, batch_first=True, total_length=time_steps
            )
        else:
            x, _ = self.rnn(x)

        x = self.layer_norm(x)
        x = self.activation(x)
        x = self.dropout_layer(x)
        x = self.fc(x)
        return x
