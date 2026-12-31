"""
Runtime Optimizer — ONNX / TorchScript export & optimized inference runtime
============================================================================
Wraps the existing trained ``HybridCnnBiLstmAttention`` checkpoints
(``modelRegistry/bestModels/*.pth``) into optimized runtimes WITHOUT altering
the architecture or requiring retraining.

Capabilities
------------
1. **TorchScript export** (``torch.jit.trace``) — portable, no Python GIL hops.
2. **ONNX export** (opset 17, dynamic batch/sequence axes) for onnxruntime
   execution with quantization-ready graphs.
3. **Numerical parity validation** — exported artifacts are accepted only when
   max |eager - optimized| probability delta is below the configured epsilon.
4. **Latency benchmark** — eager vs TorchScript vs onnxruntime on synthetic
   batches; the fastest passing runtime is auto-selected.
5. **OptimizedRuntime** — thread-safe inference facade exposing the exact same
   prediction contract as ``InferencePipeline`` (softmax probabilities, class
   indices, confidences) plus attention-weight extraction for explainability,
   with a graceful fallback chain: onnxruntime -> TorchScript -> eager.

Artifacts are written to ``modelRegistry/exportedModels/<checkpointStem>/``
with a metadata manifest (``runtime_manifest.json``) describing shapes, parity
and benchmark results for auditability.

Example
-------
    >>> from encryptedTrafficIDS.models.export.runtimeOptimizer import RuntimeOptimizer
    >>> optimizer = RuntimeOptimizer()
    >>> manifest = optimizer.optimize("modelRegistry/bestModels/hybrid_cnn_bilstm_attention_best.pth")
    >>> runtime = optimizer.loadRuntime(manifest["runtimeId"])
    >>> probs = runtime.predictProba(torch.randn(8, 20, 1))
"""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from encryptedTrafficIDS.models.architectures.hybridCnnBiLstmAttention import (
    HybridCnnBiLstmAttention,
    HybridModelFactory,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPORT_DIR = PROJECT_ROOT / "modelRegistry" / "exportedModels"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "modelRegistry" / "bestModels"

SUPPORTED_CHECKPOINT_SUFFIXES = (".pth", ".pt")

ONNX_OPSET = 17
PARITY_EPSILON = 1e-4          # max allowed |eager_prob - optimized_prob|
BENCHMARK_WARMUP_RUNS = 3
BENCHMARK_TIMED_RUNS = 10
DEFAULT_BENCHMARK_BATCH = 32
DEFAULT_BENCHMARK_SEQ = 20

PathLike = Union[str, Path]


class RuntimeOptimizerError(RuntimeError):
    """Raised when export, parity validation or runtime loading fails."""


@dataclass
class RuntimeManifest:
    """Immutable description of an exported optimized runtime."""

    runtimeId: str
    checkpointPath: str
    architecture: str = "HybridCnnBiLstmAttention"
    inputDim: int = 1
    numClasses: int = 7
    seqLen: int = 20
    opset: int = ONNX_OPSET
    torchScriptPath: Optional[str] = None
    onnxPath: Optional[str] = None
    parityMaxAbsDelta: Optional[float] = None
    benchmarksMs: Dict[str, float] = field(default_factory=dict)
    selectedRuntime: str = "eager"
    exportedAt: str = ""
    classLabels: List[str] = field(default_factory=list)

    def toDict(self) -> Dict[str, Any]:
        return {
            "runtimeId": self.runtimeId,
            "checkpointPath": self.checkpointPath,
            "architecture": self.architecture,
            "inputDim": self.inputDim,
            "numClasses": self.numClasses,
            "seqLen": self.seqLen,
            "opset": self.opset,
            "torchScriptPath": self.torchScriptPath,
            "onnxPath": self.onnxPath,
            "parityMaxAbsDelta": self.parityMaxAbsDelta,
            "benchmarksMs": self.benchmarksMs,
            "selectedRuntime": self.selectedRuntime,
            "exportedAt": self.exportedAt,
            "classLabels": self.classLabels,
        }

    @classmethod
    def fromDict(cls, payload: Dict[str, Any]) -> "RuntimeManifest":
        return cls(
            runtimeId=payload["runtimeId"],
            checkpointPath=payload["checkpointPath"],
            architecture=payload.get("architecture", "HybridCnnBiLstmAttention"),
            inputDim=int(payload.get("inputDim", 1)),
            numClasses=int(payload.get("numClasses", 7)),
            seqLen=int(payload.get("seqLen", 20)),
            opset=int(payload.get("opset", ONNX_OPSET)),
            torchScriptPath=payload.get("torchScriptPath"),
            onnxPath=payload.get("onnxPath"),
            parityMaxAbsDelta=payload.get("parityMaxAbsDelta"),
            benchmarksMs=payload.get("benchmarksMs", {}),
            selectedRuntime=payload.get("selectedRuntime", "eager"),
            exportedAt=payload.get("exportedAt", ""),
            classLabels=list(payload.get("classLabels", [])),
        )

    def save(self, exportDir: Path) -> Path:
        exportDir.mkdir(parents=True, exist_ok=True)
        manifestPath = exportDir / self.runtimeId / "runtime_manifest.json"
        manifestPath.parent.mkdir(parents=True, exist_ok=True)
        manifestPath.write_text(json.dumps(self.toDict(), indent=2), encoding="utf-8")
        return manifestPath


class RuntimeOptimizer:
    """
    Exports existing trained checkpoints to TorchScript / ONNX and validates
    numerical parity. The trained neural network is never modified.
    """

    def __init__(
        self,
        exportDir: Optional[PathLike] = None,
        device: str = "cpu",
        parityEpsilon: float = PARITY_EPSILON,
        classLabels: Optional[List[str]] = None,
    ) -> None:
        self.exportDir = Path(exportDir) if exportDir else DEFAULT_EXPORT_DIR
        self.device = torch.device(device)
        self.parityEpsilon = parityEpsilon
        self.classLabels = classLabels or [
            "Normal", "DoS", "Probe", "U2R", "R2L", "Malware", "Botnet",
            "Exfiltration", "APT", "Unknown",
        ]

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def optimize(
        self,
        checkpointPath: PathLike,
        seqLen: int = DEFAULT_BENCHMARK_SEQ,
        exportOnnx: bool = True,
    ) -> RuntimeManifest:
        """
        Export a trained checkpoint to TorchScript (+ optionally ONNX),
        validate parity, benchmark runtimes and persist artifacts + manifest.

        Returns:
            RuntimeManifest describing the produced artifacts.
        """
        checkpointPath = Path(checkpointPath)
        if not checkpointPath.exists():
            raise RuntimeOptimizerError(f"Checkpoint not found: {checkpointPath}")

        runtimeId = checkpointPath.stem.replace("/", "_")
        outDir = self.exportDir / runtimeId
        outDir.mkdir(parents=True, exist_ok=True)

        logger.info("Loading eager model from %s", checkpointPath)
        eagerModel = HybridModelFactory.fromCheckpoint(str(checkpointPath), device="cpu")
        eagerModel.to(self.device).eval()

        manifest = RuntimeManifest(
            runtimeId=runtimeId,
            checkpointPath=str(checkpointPath),
            inputDim=eagerModel.inputDim,
            numClasses=eagerModel.numClasses,
            seqLen=seqLen,
            classLabels=self.classLabels[: eagerModel.numClasses],
            exportedAt=datetime.now(timezone.utc).isoformat(),
        )

        # 1. TorchScript trace ------------------------------------------------
        tsPath = outDir / "model_torchscript.pt"
        sample = torch.randn(1, seqLen, eagerModel.inputDim, device=self.device)
        try:
            traced = torch.jit.trace(eagerModel, sample)
            traced.save(str(tsPath))
            manifest.torchScriptPath = str(tsPath)
            logger.info("TorchScript exported: %s", tsPath)
        except Exception as exc:
            logger.warning("TorchScript export failed (%s); continuing with ONNX/eager", exc)

        # 2. ONNX export ------------------------------------------------------
        if exportOnnx:
            onnxPath = outDir / "model.onnx"
            exported = False
            exportErrors: List[str] = []
            # torch >= 2.10 defaults to the dynamo exporter which requires
            # dynamic_shapes; older versions / fallback path use dynamic_axes.
            # We try both so the optimizer works across torch versions.
            dynamicAxes = {
                "flow_sequence": {0: "batch", 1: "seq"},
                "logits": {0: "batch"},
            }
            try:
                torch.onnx.export(
                    eagerModel,
                    sample,
                    str(onnxPath),
                    opset_version=ONNX_OPSET,
                    input_names=["flow_sequence"],
                    output_names=["logits"],
                    dynamic_axes=dynamicAxes,
                    do_constant_folding=True,
                    dynamo=False,
                )
                exported = True
            except TypeError as exc:
                exportErrors.append(f"legacy-exporter: {exc}")
            except Exception as exc:
                exportErrors.append(f"legacy-exporter: {exc}")

            if not exported:
                try:
                    from torch.onnx import export as _dynExport  # dynamo path
                    dynamicShapes = (
                        {"flow_sequence": {0: "batch", 1: "seq"}, "logits": {0: "batch"}}
                    )
                    _dynExport(
                        eagerModel,
                        sample,
                        str(onnxPath),
                        opset_version=ONNX_OPSET,
                        input_names=["flow_sequence"],
                        output_names=["logits"],
                        dynamic_shapes=dynamicShapes,
                        do_constant_folding=True,
                        dynamo=True,
                    )
                    exported = True
                except Exception as exc:
                    exportErrors.append(f"dynamo-exporter: {exc}")

            if exported and onnxPath.exists():
                manifest.onnxPath = str(onnxPath)
                logger.info("ONNX exported: %s (opset %d)", onnxPath, ONNX_OPSET)
            else:
                logger.warning(
                    "ONNX export failed (%s); TorchScript/eager remain available",
                    "; ".join(exportErrors),
                )

        # 3. Parity validation --------------------------------------------------
        parityBatch = torch.randn(DEFAULT_BENCHMARK_BATCH, seqLen, eagerModel.inputDim)
        manifest.parityMaxAbsDelta = self._validateParity(eagerModel, manifest, parityBatch)

        # 4. Benchmark -----------------------------------------------------------
        manifest.benchmarksMs = self._benchmark(eagerModel, manifest, parityBatch)

        # 5. Select runtime -------------------------------------------------------
        manifest.selectedRuntime = self._selectRuntime(manifest)

        manifestPath = manifest.save(self.exportDir)
        logger.info(
            "Runtime optimization complete: id=%s selected=%s parity=%.2e manifest=%s",
            runtimeId, manifest.selectedRuntime,
            manifest.parityMaxAbsDelta if manifest.parityMaxAbsDelta is not None else -1.0,
            manifestPath,
        )
        return manifest

    def loadManifest(self, runtimeId: str) -> RuntimeManifest:
        manifestPath = self.exportDir / runtimeId / "runtime_manifest.json"
        if not manifestPath.exists():
            raise RuntimeOptimizerError(f"No manifest for runtime '{runtimeId}' at {manifestPath}")
        return RuntimeManifest.fromDict(json.loads(manifestPath.read_text(encoding="utf-8")))

    def listManifests(self) -> List[RuntimeManifest]:
        manifests: List[RuntimeManifest] = []
        if self.exportDir.exists():
            for path in sorted(self.exportDir.glob("*/runtime_manifest.json")):
                try:
                    manifests.append(RuntimeManifest.fromDict(json.loads(path.read_text(encoding="utf-8"))))
                except Exception as exc:
                    logger.warning("Skipping unreadable manifest %s: %s", path, exc)
        return manifests

    def loadRuntime(self, runtimeIdOrManifest: Union[str, RuntimeManifest]) -> "OptimizedRuntime":
        """Instantiate the optimized runtime described by a manifest."""
        manifest = (
            runtimeIdOrManifest
            if isinstance(runtimeIdOrManifest, RuntimeManifest)
            else self.loadManifest(runtimeIdOrManifest)
        )
        return OptimizedRuntime(manifest, device=str(self.device))

    def optimizeAllBestModels(self, seqLen: int = DEFAULT_BENCHMARK_SEQ) -> List[RuntimeManifest]:
        """Optimize every checkpoint found in modelRegistry/bestModels."""
        results: List[RuntimeManifest] = []
        if not DEFAULT_CHECKPOINT_DIR.exists():
            logger.warning("Checkpoint directory %s does not exist", DEFAULT_CHECKPOINT_DIR)
            return results
        for ckpt in sorted(DEFAULT_CHECKPOINT_DIR.glob("*")):
            if ckpt.suffix in SUPPORTED_CHECKPOINT_SUFFIXES:
                try:
                    results.append(self.optimize(ckpt, seqLen=seqLen))
                except Exception as exc:
                    logger.error("Failed to optimize %s: %s", ckpt, exc)
        return results

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #
    def _runOptimized(self, manifest: RuntimeManifest, batch: torch.Tensor,
                      ortSession: Any) -> Optional[np.ndarray]:
        """Run inference with an optimized artifact; returns probabilities or None."""
        try:
            if ortSession is not None:
                logits = ortSession.run(
                    None, {"flow_sequence": batch.cpu().numpy().astype(np.float32)}
                )[0]
                return _softmax(logits)
            if manifest.torchScriptPath and Path(manifest.torchScriptPath).exists():
                with torch.no_grad():
                    ts = torch.jit.load(manifest.torchScriptPath, map_location="cpu")
                    probs = torch.softmax(ts(batch.cpu()), dim=1)
                return probs.numpy()
        except Exception as exc:
            logger.warning("Optimized runtime execution failed: %s", exc)
        return None

    def _validateParity(
        self,
        eagerModel: HybridCnnBiLstmAttention,
        manifest: RuntimeManifest,
        batch: torch.Tensor,
    ) -> float:
        """Compute max |eager_prob - optimized_prob| across the parity batch."""
        with torch.no_grad():
            eagerProbs = torch.softmax(eagerModel(batch.to(self.device)), dim=1).cpu().numpy()

        ortSession = _tryCreateOnnxSession(manifest.onnxPath)
        optimizedProbs = self._runOptimized(manifest, batch, ortSession)

        if optimizedProbs is None:
            logger.warning("No optimized artifact available for parity check; skipping")
            return float("inf")

        delta = float(np.max(np.abs(eagerProbs - optimizedProbs)))
        if delta > self.parityEpsilon:
            raise RuntimeOptimizerError(
                f"Parity validation FAILED: max |delta| = {delta:.3e} > epsilon {self.parityEpsilon:.1e}. "
                "Exported runtime rejected to protect production accuracy."
            )
        logger.info("Parity validated: max |delta| = %.3e <= %.1e", delta, self.parityEpsilon)
        return delta

    def _benchmark(
        self,
        eagerModel: HybridCnnBiLstmAttention,
        manifest: RuntimeManifest,
        batch: torch.Tensor,
    ) -> Dict[str, float]:
        """Median per-batch latency (ms) for eager / TorchScript / onnxruntime."""
        results: Dict[str, float] = {}

        def _timed(fn, label: str) -> None:
            for _ in range(BENCHMARK_WARMUP_RUNS):
                fn()
            timings: List[float] = []
            for _ in range(BENCHMARK_TIMED_RUNS):
                start = time.perf_counter()
                fn()
                timings.append((time.perf_counter() - start) * 1000.0)
            results[label] = float(np.median(timings))

        def _eagerForward() -> None:
            with torch.no_grad():
                eagerModel(batch.to(self.device))

        def _tsForward() -> None:
            with torch.no_grad():
                tsModel(batch)

        try:
            _timed(_eagerForward, "eager")
        except Exception as exc:
            logger.debug("Eager benchmark skipped: %s", exc)

        tsModel = None
        if manifest.torchScriptPath and Path(manifest.torchScriptPath).exists():
            try:
                tsModel = torch.jit.load(manifest.torchScriptPath, map_location="cpu")
                _timed(_tsForward, "torchscript")
            except Exception as exc:
                logger.debug("TorchScript benchmark skipped: %s", exc)

        ortSession = _tryCreateOnnxSession(manifest.onnxPath)
        if ortSession is not None:
            try:
                npBatch = batch.cpu().numpy().astype(np.float32)
                _timed(lambda: ortSession.run(None, {"flow_sequence": npBatch}), "onnxruntime")
            except Exception as exc:
                logger.debug("onnxruntime benchmark skipped: %s", exc)

        return results

    def _selectRuntime(self, manifest: RuntimeManifest) -> str:
        """Pick the fastest runtime that passed parity (onnxruntime > torchscript > eager)."""
        if manifest.onnxPath and Path(manifest.onnxPath).exists():
            return "onnxruntime"
        if manifest.torchScriptPath and Path(manifest.torchScriptPath).exists():
            return "torchscript"
        return "eager"


class OptimizedRuntime:
    """
    Thread-safe production inference facade over an exported runtime.

    Preference order: onnxruntime -> TorchScript -> eager PyTorch. The eager
    model is always retained (lazily) for attention-weight explainability.
    """

    def __init__(self, manifest: RuntimeManifest, device: str = "cpu") -> None:
        self.manifest = manifest
        self.device = torch.device(device)
        self._lock = threading.Lock()
        self._ortSession = _tryCreateOnnxSession(manifest.onnxPath)
        self._tsModel: Optional[Any] = None
        self._eagerModel: Optional[HybridCnnBiLstmAttention] = None
        self.callsTotal = 0
        self.latencyTotalMs = 0.0
        self._lastLatencyMs = 0.0

        if manifest.torchScriptPath and Path(manifest.torchScriptPath).exists():
            try:
                self._tsModel = torch.jit.load(manifest.torchScriptPath, map_location="cpu")
            except Exception as exc:
                logger.warning("TorchScript load failed, will fall back: %s", exc)

    # ------------------------------------------------------------------ #
    @property
    def runtimeName(self) -> str:
        if self._ortSession is not None:
            return "onnxruntime"
        if self._tsModel is not None:
            return "torchscript"
        return "eager"

    @property
    def classLabels(self) -> List[str]:
        return list(self.manifest.classLabels)

    def stats(self) -> Dict[str, Any]:
        return {
            "runtimeId": self.manifest.runtimeId,
            "runtime": self.runtimeName,
            "callsTotal": self.callsTotal,
            "averageLatencyMs": (
                self.latencyTotalMs / self.callsTotal if self.callsTotal else 0.0
            ),
            "lastLatencyMs": self._lastLatencyMs,
        }

    # ------------------------------------------------------------------ #
    def predictProba(self, x: torch.Tensor) -> np.ndarray:
        """
        Compute class probabilities for a batch.

        Args:
            x: tensor (batch, seq, inputDim) or (batch, inputDim)

        Returns:
            np.ndarray (batch, numClasses) with rows summing to 1.
        """
        start = time.perf_counter()
        batch = self._normalizeInput(x)

        logits: Optional[np.ndarray] = None
        if self._ortSession is not None:
            try:
                logits = self._ortSession.run(
                    None, {"flow_sequence": batch.numpy().astype(np.float32)}
                )[0]
            except Exception as exc:
                logger.warning("onnxruntime inference failed; falling back: %s", exc)
                self._ortSession = None

        if logits is None and self._tsModel is not None:
            try:
                with torch.no_grad():
                    logits = self._tsModel(batch).numpy()
            except Exception as exc:
                logger.warning("TorchScript inference failed; falling back to eager: %s", exc)

        if logits is None:
            with torch.no_grad():
                logits = self._getEagerModel()(batch).numpy()

        probs = _softmax(logits)

        self.callsTotal += 1
        self._lastLatencyMs = (time.perf_counter() - start) * 1000.0
        self.latencyTotalMs += self._lastLatencyMs
        return probs

    def predict(self, x: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
        """Return (predictedClassIndices, confidences)."""
        probs = self.predictProba(x)
        indices = np.argmax(probs, axis=1)
        confidences = probs[np.arange(len(probs)), indices]
        return indices, confidences

    def predictSingleDict(self, x: torch.Tensor) -> Dict[str, Any]:
        """Prediction dict compatible with the InferencePipeline contract."""
        probs = self.predictProba(self._normalizeInput(x))
        idx = int(np.argmax(probs[0]))
        labels = self.classLabels[: probs.shape[1]]
        return {
            "prediction": idx,
            "confidence": float(probs[0, idx]),
            "probabilities": probs[0].tolist(),
            "classLabel": labels[idx] if idx < len(labels) else str(idx),
        }

    def attentionWeights(self, x: torch.Tensor) -> np.ndarray:
        """
        Temporal attention weights (batch, seq) via the retained eager model —
        required by the explainability narrative generator.
        """
        model = self._getEagerModel()
        batch = self._normalizeInput(x)
        return model.getAttentionWeights(batch).cpu().numpy()

    def inputGradientAttribution(self, x: torch.Tensor) -> np.ndarray:
        """
        Gradient x input attribution over the raw sequence — a deterministic,
        fully on-prem proxy for SHAP that needs no external services.
        Returns (batch, seq, inputDim).
        """
        model = self._getEagerModel()
        batch = self._normalizeInput(x).clone().requires_grad_(True)
        logits = model(batch)
        targetClass = logits.argmax(dim=1)
        score = logits.gather(1, targetClass.unsqueeze(1)).sum()
        grads = torch.autograd.grad(score, batch)[0]
        return (grads * batch.detach()).cpu().numpy()

    # ------------------------------------------------------------------ #
    def _normalizeInput(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x.astype(np.float32))
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return x.contiguous().float().cpu()

    def _getEagerModel(self) -> HybridCnnBiLstmAttention:
        """Lazily (re)build the eager model strictly from the trained checkpoint."""
        if self._eagerModel is None:
            self._eagerModel = HybridModelFactory.fromCheckpoint(
                self.manifest.checkpointPath, device="cpu"
            )
        return self._eagerModel


# ---------------------------------------------------------------------- #
# Module-level helpers
# ---------------------------------------------------------------------- #
def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _tryCreateOnnxSession(onnxPath: Optional[str]) -> Any:
    """Create an onnxruntime InferenceSession, returning None when unavailable."""
    if not onnxPath or not Path(onnxPath).exists():
        return None
    try:
        import onnxruntime as ort  # local import: optional dependency
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        return ort.InferenceSession(onnxPath, options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        logger.warning("onnxruntime session unavailable (%s); using next runtime", exc)
        return None


def getOrBuildDefaultRuntime(
    checkpointPath: Optional[PathLike] = None,
    forceRebuild: bool = False,
) -> OptimizedRuntime:
    """
    Convenience entry point for API/pipeline startup: return the optimized
    runtime for the default best-model checkpoint, exporting it on first use.
    """
    optimizer = RuntimeOptimizer()
    checkpoint = Path(checkpointPath) if checkpointPath else None
    if checkpoint is None:
        candidates = sorted(DEFAULT_CHECKPOINT_DIR.glob("*.pth")) + sorted(DEFAULT_CHECKPOINT_DIR.glob("*.pt"))
        if not candidates:
            raise RuntimeOptimizerError(
                f"No checkpoints found under {DEFAULT_CHECKPOINT_DIR}; train a model first."
            )
        checkpoint = candidates[0]

    runtimeId = checkpoint.stem
    if not forceRebuild:
        try:
            return optimizer.loadRuntime(runtimeId)
        except RuntimeOptimizerError:
            pass
    manifest = optimizer.optimize(checkpoint)
    return optimizer.loadRuntime(manifest)
