"""Multi-modal trajectory predictor (GRU-MDN neural network + kinematic fallback).

Trained strictly on nominal (calm) traffic so that distribution shifts
(behavioral shift, multi-modal switch, heavy-tailed sensor noise) genuinely
stress-test online conformal calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn


@dataclass
class MultiModalPrediction:
    """Multi-modal trajectory forecast for one surrounding agent over horizon H.

    Attributes:
        means: (M, H, 2) world-frame predicted vehicle centres [px, py] in m
        headings: (M, H) world-frame predicted headings (rad)
        scales_local: (M, H, 2) tangent-frame [sigma_long, sigma_lat] in m
        probs: (M,) mode probabilities summing to 1
        velocities: (M, H, 2) finite-difference world velocities in m/s
    """
    means: np.ndarray
    headings: np.ndarray
    scales_local: np.ndarray
    probs: np.ndarray
    velocities: np.ndarray


class MultiModalGRUPredictorNet(nn.Module):
    """Lightweight PyTorch GRU Mixture-Density Network for multi-modal trajectory prediction.

    Input: agent local-frame history of length L_hist with features [dx, dy, vx, vy, dpsi]
    Output:
      - mode logits: (B, M)
      - local displacement trajectories: (B, M, H, 2) in agent's current heading frame
      - standard deviations (m) in the predicted tangent frame at each step
    """

    def __init__(
        self,
        input_dim: int = 5,
        hidden_dim: int = 64,
        num_modes: int = 3,
        horizon: int = 15,
        dt: float = 0.1,
    ):
        super().__init__()
        self.num_modes = num_modes
        self.horizon = horizon
        self.dt = dt
        self.encoder = nn.GRU(input_dim, hidden_dim, num_layers=2, batch_first=True)
        self.head_logits = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_modes),
        )
        self.head_traj = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_modes * horizon * 2),
        )
        self.head_scale = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Linear(128, num_modes * horizon * 2),
        )

    def forward(
        self, hist_feat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        _, h_n = self.encoder(hist_feat)
        h = h_n[-1]  # (B, hidden_dim)
        logits = self.head_logits(h)  # (B, M)

        # Physics constant-velocity skip prior in agent's current heading frame
        v_curr = hist_feat[:, -1, 2:4]  # (B, 2) [vx_local, vy_local]
        t_steps = (
            torch.arange(1, self.horizon + 1, device=hist_feat.device, dtype=hist_feat.dtype)
            * self.dt
        ).view(1, 1, self.horizon, 1)
        cv_prior = v_curr.view(-1, 1, 1, 2) * t_steps  # (B, 1, H, 2)

        # Predict smooth residual accelerations / displacements around CV prior
        raw_d = self.head_traj(h).view(-1, self.num_modes, self.horizon, 2)
        res_disp = torch.cumsum(torch.tanh(raw_d) * 0.65, dim=2)
        means_local = cv_prior + res_disp

        raw_log_s = self.head_scale(h).view(-1, self.num_modes, self.horizon, 2)
        # Physical scales in metres along and normal to the predicted heading.
        floor = raw_log_s.new_tensor([0.20, 0.12])
        scales_local = (torch.nn.functional.softplus(raw_log_s) + floor).clamp_max(4.5)
        return logits, means_local, scales_local


def encode_agent_history(history: list[np.ndarray], hist_len: int = 6) -> tuple[np.ndarray, np.ndarray, float]:
    """Convert recent agent history [px, py, v, psi] into current heading-aligned local features."""
    if len(history) < hist_len:
        pad = [history[0]] * (hist_len - len(history))
        seq = pad + list(history)
    else:
        seq = list(history[-hist_len:])

    curr = seq[-1]
    origin = curr[:2].copy()
    psi0 = float(curr[3])
    c, s = math.cos(-psi0), math.sin(-psi0)
    rot_inv = np.array([[c, -s], [s, c]], dtype=np.float64)

    feats = np.zeros((hist_len, 5), dtype=np.float32)
    for t_i, st in enumerate(seq):
        dp = rot_inv @ (st[:2] - origin)
        vel_w = np.array([st[2] * math.cos(st[3]), st[2] * math.sin(st[3])], dtype=np.float64)
        vel_l = rot_inv @ vel_w
        dpsi = (st[3] - psi0 + math.pi) % (2.0 * math.pi) - math.pi
        feats[t_i] = [dp[0], dp[1], vel_l[0], vel_l[1], dpsi]
    return feats, origin, psi0


class TrajectoryPredictor:
    """Wrapper combining trained GRU-MDN neural network with physics-consistent multi-modal output."""

    def __init__(
        self,
        num_modes: int = 3,
        horizon: int = 15,
        dt: float = 0.1,
        hist_len: int = 6,
        weights_path: str | Path | None = None,
    ):
        self.num_modes = num_modes
        self.horizon = horizon
        self.dt = dt
        self.hist_len = hist_len
        self.device = torch.device("cpu")
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        self.model = MultiModalGRUPredictorNet(
            input_dim=5, hidden_dim=64, num_modes=num_modes, horizon=horizon, dt=dt
        ).to(self.device)
        self.trained = False

        if weights_path is not None:
            state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            self.model.eval()
            self.trained = True

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), path)

    def predict_batch(
        self, histories: dict[int, list[np.ndarray]]
    ) -> dict[int, MultiModalPrediction]:
        """Predict M future trajectory modes for all observed agents."""
        if not histories:
            return {}

        agent_ids = list(histories.keys())
        feat_list = []
        origins = []
        psi0s = []
        curr_states = []
        for aid in agent_ids:
            f, orig, psi0 = encode_agent_history(histories[aid], self.hist_len)
            feat_list.append(f)
            origins.append(orig)
            psi0s.append(psi0)
            curr_states.append(histories[aid][-1])

        if self.trained:
            x_tensor = torch.from_numpy(np.stack(feat_list, axis=0)).to(self.device)
            with torch.no_grad():
                logits, means_l, scales_l = self.model(x_tensor)
                probs_np = torch.softmax(logits, dim=-1).cpu().numpy()
                means_l_np = means_l.cpu().numpy().astype(np.float64)
                scales_l_np = scales_l.cpu().numpy().astype(np.float64)
        else:
            # Physics-based multi-modal fallback (lane-keep, left/right lane-change or brake)
            B = len(agent_ids)
            probs_np = np.zeros((B, self.num_modes), dtype=np.float64)
            means_l_np = np.zeros((B, self.num_modes, self.horizon, 2), dtype=np.float64)
            scales_l_np = np.zeros((B, self.num_modes, self.horizon, 2), dtype=np.float64)
            t_grid = np.arange(1, self.horizon + 1, dtype=np.float64) * self.dt
            for b, st in enumerate(curr_states):
                v0 = max(float(st[2]), 0.5)
                # Mode 0: constant velocity; Mode 1: lateral drift left / decel; Mode 2: lateral drift right
                probs_np[b] = [0.65, 0.20, 0.15]
                means_l_np[b, 0, :, 0] = v0 * t_grid
                means_l_np[b, 0, :, 1] = 0.0
                means_l_np[b, 1, :, 0] = np.maximum(0.0, v0 * t_grid - 0.8 * t_grid**2)
                means_l_np[b, 1, :, 1] = 1.1 * (1.0 - np.exp(-0.9 * t_grid))
                means_l_np[b, 2, :, 0] = np.maximum(0.0, v0 * t_grid - 0.8 * t_grid**2)
                means_l_np[b, 2, :, 1] = -1.1 * (1.0 - np.exp(-0.9 * t_grid))
                scales_l_np[b, :, :, 0] = 0.22 + 0.55 * t_grid[None, :]
                scales_l_np[b, :, :, 1] = 0.12 + 0.16 * t_grid[None, :]

        out: dict[int, MultiModalPrediction] = {}
        for b, aid in enumerate(agent_ids):
            orig = origins[b]
            psi0 = psi0s[b]
            c, s = math.cos(psi0), math.sin(psi0)
            rot = np.array([[c, -s], [s, c]], dtype=np.float64)

            means_w = np.einsum("ij,mhj->mhi", rot, means_l_np[b]) + orig[None, None, :]
            # Compute headings and velocities via finite differences
            vels = np.zeros_like(means_w)
            vels[:, 0, :] = (means_w[:, 0, :] - orig[None, :]) / self.dt
            vels[:, 1:, :] = (means_w[:, 1:, :] - means_w[:, :-1, :]) / self.dt
            headings = np.full((self.num_modes, self.horizon), psi0, dtype=np.float64)
            speed = np.linalg.norm(vels, axis=-1)
            mask = speed > 0.4
            headings[mask] = np.arctan2(vels[mask, 1], vels[mask, 0])

            scales = scales_l_np[b]
            out[aid] = MultiModalPrediction(
                means=means_w,
                headings=headings,
                scales_local=scales,
                probs=probs_np[b],
                velocities=vels,
            )
        return out
