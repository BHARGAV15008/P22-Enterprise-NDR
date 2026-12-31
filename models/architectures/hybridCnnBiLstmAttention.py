"""
Hybrid CNN-BiLSTM-Attention Model
==================================
Canonical architecture definition for the P22 encrypted-traffic classifier.

The state-dict schema produced by this class is byte-for-byte compatible with
the trained checkpoints shipped in ``modelRegistry/bestModels/*.pth`` and
``outputs/*/models/hybrid_cnn_bilstm_attention_best.pth``:

    conv_layers.{0,1,2}.weight   Conv1d(1->32, 32->64, 64->128), kernel=3
    bn_layers.{0,1,2}            BatchNorm1d per conv block
    lstm                         BiLSTM(hidden=128, layers=2, batch_first)
    attention                    Linear(256 -> 1) temporal attention
    fc1/bn_fc1                   Linear(256 -> 128)
    fc2/bn_fc2                   Linear(128 -> 64)
    fc3                          Linear(64 -> numClasses)

The definition below reconstructs the identical computation graph so trained
weights load with ``strict=True`` and no retraining is required.
"""

import logging
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)

DEFAULT_CNN_FILTERS: List[int] = [32, 64, 128]
DEFAULT_KERNEL_SIZES: List[int] = [3, 3, 3]
DEFAULT_POOL_SIZES: List[int] = [2, 2, 2]


class HybridCnnBiLstmAttention(nn.Module):
    """
    Hybrid CNN-BiLSTM-Attention network for encrypted traffic classification.

    Input  : (batch, seq_len, inputFeatures)   e.g. per-timestep feature dim of 1
    Output : (batch, numClasses)               raw logits (apply softmax externally)

    Pipeline:
        Conv1d stack + BN + ReLU + MaxPool + Dropout
        -> stacked bidirectional LSTM
        -> additive temporal attention pooling (softmax over sequence)
        -> MLP classification head (BN + ReLU + Dropout between layers)
    """

    def __init__(
        self,
        inputDim: int = 1,
        numClasses: int = 7,
        seqLen: int = 20,
        cnnChannels: Optional[List[int]] = None,
        lstmHidden: int = 128,
        lstmLayers: int = 2,
        bidirectional: bool = True,
        kernelSizes: Optional[List[int]] = None,
        poolSizes: Optional[List[int]] = None,
        dropout: float = 0.3,
        useAttention: bool = True,
    ):
        super().__init__()

        cnnChannels = list(cnnChannels or DEFAULT_CNN_FILTERS)
        kernelSizes = list(kernelSizes or DEFAULT_KERNEL_SIZES[: len(cnnChannels)])
        poolSizes = list(poolSizes or DEFAULT_POOL_SIZES[: len(cnnChannels)])

        self.inputDim = inputDim
        self.numClasses = numClasses
        self.seqLen = seqLen
        self.cnnChannels = cnnChannels
        self.lstmHidden = lstmHidden
        self.lstmLayers = lstmLayers
        self.bidirectional = bidirectional
        self.useAttention = useAttention

        # --- CNN feature extractor -------------------------------------------
        self.conv_layers = nn.ModuleList()
        self.bn_layers = nn.ModuleList()
        self.pool_layers = nn.ModuleList()

        inChannels = inputDim
        for filters, kernel, pool in zip(cnnChannels, kernelSizes, poolSizes):
            self.conv_layers.append(nn.Conv1d(inChannels, filters, kernel, padding=kernel // 2))
            self.bn_layers.append(nn.BatchNorm1d(filters))
            self.pool_layers.append(nn.MaxPool1d(pool))
            inChannels = filters

        cnnOutDim = cnnChannels[-1]

        # --- Temporal BiLSTM --------------------------------------------------
        self.lstm = nn.LSTM(
            input_size=cnnOutDim,
            hidden_size=lstmHidden,
            num_layers=lstmLayers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if lstmLayers > 1 else 0,
        )

        lstmOutDim = lstmHidden * (2 if bidirectional else 1)
        self.lstmOutputSize = lstmOutDim

        # --- Temporal attention pooling ----------------------------------------
        self.attention = nn.Linear(lstmOutDim, 1) if useAttention else None

        # --- Classification head ------------------------------------------------
        self.fc1 = nn.Linear(lstmOutDim, 128)
        self.bn_fc1 = nn.BatchNorm1d(128)
        self.fc2 = nn.Linear(128, 64)
        self.bn_fc2 = nn.BatchNorm1d(64)
        self.fc3 = nn.Linear(64, numClasses)

        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

        logger.info(
            "HybridCnnBiLstmAttention initialized: inputDim=%d numClasses=%d "
            "cnnChannels=%s lstmHidden=%d lstmLayers=%d bidirectional=%s",
            inputDim, numClasses, cnnChannels, lstmHidden, lstmLayers, bidirectional,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: (batch, seq_len, inputDim) or (batch, inputDim)

        Returns:
            Logits of shape (batch, numClasses)
        """
        if x.dim() == 2:
            x = x.unsqueeze(1)

        # (batch, seq_len, features) -> (batch, features, seq_len) for Conv1d
        x = x.permute(0, 2, 1)

        for conv, bn, pool in zip(self.conv_layers, self.bn_layers, self.pool_layers):
            x = pool(self.relu(bn(conv(x))))
            x = self.dropout(x)

        # (batch, channels, seq_len') -> (batch, seq_len', channels) for LSTM
        x = x.permute(0, 2, 1)

        lstmOut, _ = self.lstm(x)

        if self.attention is not None:
            scores = self.attention(lstmOut)                    # (batch, seq, 1)
            weights = F.softmax(scores, dim=1)
            context = (lstmOut * weights).sum(dim=1)            # (batch, 2*hidden)
        else:
            context = lstmOut[:, -1, :]

        out = self.relu(self.bn_fc1(self.fc1(context)))
        out = self.dropout(out)
        out = self.relu(self.bn_fc2(self.fc2(out)))
        out = self.dropout(out)
        return self.fc3(out)

    def getAttentionWeights(self, x: torch.Tensor) -> torch.Tensor:
        """Return temporal attention weights for explainability (batch, seq)."""
        wasTraining = self.training
        self.eval()
        with torch.no_grad():
            if x.dim() == 2:
                x = x.unsqueeze(1)
            h = x.permute(0, 2, 1)
            for conv, bn, pool in zip(self.conv_layers, self.bn_layers, self.pool_layers):
                h = pool(self.relu(bn(conv(h))))
            h = h.permute(0, 2, 1)
            lstmOut, _ = self.lstm(h)
            if self.attention is None:
                weights = torch.ones(lstmOut.shape[1], device=x.device)
                weights = weights / weights.sum()
                weights = weights.unsqueeze(0).expand(lstmOut.shape[0], -1)
            else:
                weights = F.softmax(self.attention(lstmOut), dim=1).squeeze(-1)
        if wasTraining:
            self.train()
        return weights

    def getNumParameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def getLayerInfo(self) -> Dict[str, Any]:
        return {
            "inputDim": self.inputDim,
            "numClasses": self.numClasses,
            "seqLen": self.seqLen,
            "cnnChannels": self.cnnChannels,
            "lstmHidden": self.lstmHidden,
            "lstmLayers": self.lstmLayers,
            "bidirectional": self.bidirectional,
            "lstmOutputSize": self.lstmOutputSize,
            "numParameters": self.getNumParameters(),
        }


class HybridModelFactory:
    """Factory used by services.modelTrainingService and CLI to build the hybrid model."""

    @staticmethod
    def create(
        modelType: str = "standard",
        inputFeatures: int = 1,
        numClasses: int = 7,
        **kwargs: Any,
    ) -> HybridCnnBiLstmAttention:
        if modelType not in ("standard", "hybrid", "cnn_bilstm_attention",
                             "hybrid_cnn_bilstm_attention"):
            raise ValueError(
                f"Unknown model type: {modelType}. "
                "Supported: standard, hybrid, cnn_bilstm_attention, hybrid_cnn_bilstm_attention"
            )
        return HybridCnnBiLstmAttention(inputDim=inputFeatures, numClasses=numClasses, **kwargs)

    @staticmethod
    def fromCheckpoint(checkpointPath: str, device: str = "cpu") -> HybridCnnBiLstmAttention:
        """
        Build the model and strictly load a trained checkpoint, inferring the
        architecture hyper-parameters from the state-dict tensor shapes.

        This is the single source of truth used by models.export.runtimeOptimizer.
        """
        stateDict = torch.load(checkpointPath, map_location=device, weights_only=False)
        if isinstance(stateDict, dict) and "model_state_dict" in stateDict:
            stateDict = stateDict["model_state_dict"]

        inputDim = int(stateDict["conv_layers.0.weight"].shape[1])
        numClasses = int(stateDict["fc3.bias"].shape[0])
        cnnChannels = [
            int(stateDict[f"conv_layers.{i}.weight"].shape[0])
            for i in range(len([k for k in stateDict if k.startswith("conv_layers.")
                                 and k.endswith(".weight")]))
        ]
        lstmHidden = int(stateDict["lstm.weight_hh_l0"].shape[0]) // 4
        lstmLayers = len({
            int(k.rsplit("_l", 1)[1].split("_")[0])
            for k in stateDict
            if k.startswith("lstm.weight_ih_l")
        })
        bidirectional = "lstm.weight_ih_l0_reverse" in stateDict
        dropout = 0.3

        model = HybridCnnBiLstmAttention(
            inputDim=inputDim,
            numClasses=numClasses,
            cnnChannels=cnnChannels,
            lstmHidden=lstmHidden,
            lstmLayers=lstmLayers,
            bidirectional=bidirectional,
            dropout=dropout,
        )
        model.load_state_dict(stateDict, strict=True)
        model.eval()
        logger.info("Loaded checkpoint %s (inputDim=%d numClasses=%d)",
                    checkpointPath, inputDim, numClasses)
        return model
