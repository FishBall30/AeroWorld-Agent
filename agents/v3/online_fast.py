"""Accelerated panel fitting. The CPU path is the frozen reference.

Every registered node contributes to the loss, including identical or zero
observations. Only network evaluations on identical float32 inputs are shared.
CUDA graphs retain the same parameter and AdamW state addresses across resets.
"""
from math import fsum
from time import perf_counter

import numpy as np
import torch

from agents.v3.online_panel import PanelFast


_SIZES = (128, 512, 1024, 2048, 4096)


def _panel(history):
    if not 1 <= len(history) <= 32:
        raise ValueError("Expected one to 32 settled frames")
    x, y = (np.asarray(a) for a in zip(*history, strict=True))
    if (x.ndim != 3 or x.shape[2] != 4 or not 1 <= x.shape[1] <= 128 or y.shape != x.shape[:2]
            or any(v.dtype.kind not in "fiu" or not (0 <= v.min() and v.max() <= 1.) for v in (x, y))):
        raise ValueError("Expected aligned finite normalized features and targets")
    return x.astype("d", copy=False).reshape(-1, 4), y.astype("d", copy=False).ravel()


def _groups(x, y, weights):
    """Preserve the weighted loss including within-group variation.

    For residual r_i and positive weight w_i, sum_i w_i (f_g - r_i)^2 =
    W_g (f_g - mean_g)^2 + sum_i w_i (r_i - mean_g)^2 in each group g.
    Original rows stay in issue order for projection and unweighted MSE.
    """
    inputs = np.ascontiguousarray(x, dtype=np.float32)
    residual = y.astype(np.float32) - inputs[:, 3]
    keys = inputs.view("V16").ravel()
    _, idx, inverse = np.unique(keys, return_index=True, return_inverse=True)
    # Time weights are shared equally by every node in a frame.
    n = len(y)//len(weights)
    per_node = np.repeat(weights/weights.sum()/n, n).astype("d")
    mass = np.bincount(inverse, per_node)
    mean = np.bincount(inverse, per_node*residual)/mass
    variation = np.sum(per_node*(residual-mean[inverse])**2)
    return inputs[idx], inverse, mass, mean, float(variation)


class Fast(PanelFast):
    """One owner. Warm once before launching the asynchronous model worker."""

    def __init__(self, device="cpu", seed=42):
        self._ready = False
        super().__init__(device=device, seed=seed)
        if self.device.type == "cuda":
            self._stream = torch.cuda.Stream(device=self.device, priority=-1)
            self._stream.wait_stream(torch.cuda.current_stream(self.device))

    @torch.no_grad()
    def reset(self):
        if not self._ready:
            super().reset()
            if hasattr(self, "_stream"):
                self._stream.wait_stream(torch.cuda.current_stream(self.device))
            return
        with torch.cuda.stream(self._stream):
            self._head.load_state_dict(self._initial)
            for state in self._optimizer.state.values():
                for tensor in state.values():
                    tensor.zero_()  # Includes the AdamW update counter.
            for tensor in (self._x, self._mass, self._mean, self._variance):
                tensor.zero_()
        self._stream.synchronize()

    def _train(self, size):
        features = self._x[:size]
        for _ in range(5):
            self._optimizer.zero_grad(set_to_none=True)
            loss = (self._head(features)-self._mean[:size]).square().dot(self._mass[:size]) + self._variance
            loss.backward()
            self._optimizer.step()
        with torch.no_grad():
            return self._head(features)

    def warmup(self):
        if self.device.type == "cpu":
            return super().warmup()
        if self._ready:
            return
        with torch.cuda.stream(self._stream):
            self._initial = {k:v.clone() for k,v in self._head.state_dict().items()}
            self._optimizer = torch.optim.AdamW(self._head.parameters(), lr=.001, weight_decay=.01,
                                                capturable=True, fused=True)
            self._decay = self._weights.cpu().numpy().copy()
            self._x = torch.zeros((_SIZES[-1], 4), device=self.device, dtype=torch.float32)
            self._mean = torch.zeros(_SIZES[-1], device=self.device, dtype=torch.float64)
            self._mass = torch.zeros_like(self._mean)
            self._variance = torch.zeros((), device=self.device, dtype=torch.float64)
            self._graphs = {}
            for size in _SIZES:
                for _ in range(2):
                    self._train(size)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self._stream, capture_error_mode="thread_local"):
                    predictions = self._train(size)
                self._graphs[size] = graph, predictions
                graph.replay()
        self._ready = True
        self.reset()

    def fit(self, history):
        if self.device.type == "cpu":
            return super().fit(history)
        self._stream.synchronize()
        start = perf_counter()
        x, y = _panel(history)
        if not self._ready:
            self.warmup()
        inputs, inverse, mass, mean, variance = _groups(x, y, self._decay[-len(history):])
        n = len(inputs)
        size = next(k for k in _SIZES if k >= n)
        with torch.cuda.stream(self._stream):
            # Padding contributes exactly zero weight; never discard a unique input.
            self._mass[:size].zero_()
            self._mass[:n].copy_(torch.from_numpy(mass))
            self._mean[:n].copy_(torch.from_numpy(mean))
            self._x[:n].copy_(torch.from_numpy(inputs))
            self._variance.fill_(variance)
            graph, predictions = self._graphs[size]
            graph.replay()
            delta = predictions[:n].cpu().numpy()[inverse].astype("d")
        if not np.isfinite(delta).all():
            raise ArithmeticError("Nonfinite fast residual")
        corrected = x[:, 3] + np.clip(delta, -.15, .15)
        projected = np.minimum(np.minimum(x[:, 1], x[:, 2]), np.maximum(0., corrected))
        mse = fsum((projected-y)**2)/len(y)
        self._stream.synchronize()
        return dict(steps=len(history), mse=mse, ms=(perf_counter()-start)*1000.)

    def apply(self, rows):
        if self.device.type == "cpu":
            return super().apply(rows)
        with torch.cuda.stream(self._stream):
            return super().apply(rows)
