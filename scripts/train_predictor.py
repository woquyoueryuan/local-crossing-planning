"""Train the synthetic-only predictor and export held-out forecasts for calibration.

No evaluation or controller implementation is used. Split complete traffic
episodes before extracting overlapping windows. All positions are OBB centres.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mac_cbf.dynamics import nominal_lane_controller
from mac_cbf.predictor import TrajectoryPredictor, encode_agent_history
from mac_cbf.scenarios import InteractiveTrafficEnv, ScenarioConfig

SCENARIOS = ("highway_cutin", "onramp_merge", "intersection_cross", "braking_wave")
H, HIST, DT, SEED, EPOCHS = 15, 6, 0.1, 42, 16
RESULTS = ROOT / "results" / "refit" / "gru"


def episode_plan() -> dict[str, dict[str, list[int]]]:
    """Stratify by scenario. Each seed belongs to one split across all agents."""
    rng = np.random.default_rng(SEED)
    plan = {}
    for i, scenario in enumerate(SCENARIOS):
        seeds = (1000 + 500*i + rng.permutation(20)).tolist()
        plan[scenario] = dict(train=seeds[:17], validation=seeds[17:],
                              calibration=list(range(7000+100*i, 7010+100*i)))
    return plan


def windows(scenario: str, seed: int, *, calibration: bool):
    """Generate nominal *traffic* sequences with a scripted ego reference.

    Contact does not terminate these synthetic forecasting streams. They are
    excluded from all collision and controller performance measurements.
    """
    steps, start, stride = (110, 5, 3) if calibration else (130, 4, 2)
    cfg = ScenarioConfig(scenario=scenario, shift="nominal", episode_steps=steps, seed=seed)
    env = InteractiveTrafficEnv(cfg)
    for _ in range(steps):
        u = nominal_lane_controller(env.ego_state, cfg.ego_target_y, cfg.ego_target_v)
        env.step(u)
    # Histories include five initial extrapolated observations at t=-5,...,-1.
    for t in range(start, steps-H, stride):
        obs = {aid: states[t:t+HIST] for aid, states in env.history.items()}
        truth = {aid: np.asarray(states[t+HIST:t+HIST+H])[:, :2]
                 for aid, states in env.true_history.items()}
        yield t, obs, truth


def dataset(plan, split: str) -> TensorDataset:
    inputs, targets = [], []
    for scenario, groups in plan.items():
        for seed in groups[split]:
            for _, histories, future in windows(scenario, seed, calibration=False):
                for aid, hist in histories.items():
                    feat, origin, psi = encode_agent_history(hist, hist_len=HIST)
                    c, s = math.cos(psi), math.sin(psi)
                    rot = np.array([[c,-s],[s,c]])
                    inputs.append(feat)
                    targets.append(((future[aid]-origin) @ rot).astype(np.float32))
    return TensorDataset(torch.from_numpy(np.stack(inputs)), torch.from_numpy(np.stack(targets)))


def export_calibration(plan, predictor: TrajectoryPredictor, path: Path) -> int:
    """Store raw forecasts so every competing score can use the same examples."""
    fields = {k: [] for k in ('truth','means','headings','scales','probs','episode','step','aid')}
    for scenario, groups in plan.items():
        for seed in groups['calibration']:
            for t, obs, truth in windows(scenario, seed, calibration=True):
                for aid, p in predictor.predict_batch(obs).items():
                    for name, value in zip(fields, (truth[aid],p.means,p.headings,p.scales_local,
                                                     p.probs,seed,t,aid), strict=True):
                        fields[name].append(value)
    arrays = {k: np.asarray(v) for k,v in fields.items()}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Non-finite validation data")
    np.savez_compressed(path, **arrays)
    return len(fields['episode'])


def trajectory_nll(logits, means, scales, target, dt=DT):
    """Per-example joint NLL, one latent mode shared across all future steps.

    Conditionally independent positions have diagonal covariance in each
    predicted tangent frame. Rotate residuals before the Gaussian log density.
    """
    v = torch.diff(means, dim=-2, prepend=torch.zeros_like(means[..., :1, :])) / dt
    speed = torch.linalg.vector_norm(v, dim=-1)
    c = torch.where(speed > .4, v[..., 0] / speed.clamp_min(.4), 1.)
    s = torch.where(speed > .4, v[..., 1] / speed.clamp_min(.4), 0.)
    dx, dy = (target[:, None] - means).unbind(-1)
    local = torch.stack((c*dx+s*dy, -s*dx+c*dy), -1)
    log_density = -0.5 * ((local/scales).square()+2*torch.log(scales)+math.log(2*math.pi))
    log_joint = log_density.sum(dim=(-1, -2))
    return -torch.logsumexp(F.log_softmax(logits, dim=-1) + log_joint, dim=-1)


def multimodal_wta_nll_loss(logits, means, scales, target):
    """Scale the exact trajectory NLL AFTER marginalizing the mode."""
    nll = trajectory_nll(logits, means, scales, target).mean() / target.shape[1]
    ade = torch.linalg.vector_norm(means-target[:, None], dim=-1).mean(dim=-1)
    best, choice = ade.min(dim=-1)
    p_bar = torch.softmax(logits, dim=-1).mean(dim=0)
    entropy = -(p_bar * torch.log(p_bar.clamp_min(1e-12))).sum()
    return nll + 0.5 * best.mean() + .20 * F.cross_entropy(logits, choice) - .08 * entropy


@torch.inference_mode()
def validate(model, loader):
    model.eval()
    batches = []
    for x,y in loader:
        logits, means, scales = model(x)
        errors = torch.linalg.vector_norm(means-y[:, None], dim=-1)
        ade = errors.mean(dim=-1)
        fde = errors[..., -1]
        top = logits.argmax(dim=-1, keepdim=True)
        batches.append(torch.stack((
            trajectory_nll(logits, means, scales, y),
            ade.min(dim=-1).values, ade.gather(1,top).squeeze(-1),
            fde.min(dim=-1).values, fde.gather(1,top).squeeze(-1)), dim=-1))
    vals = torch.cat(batches).double().mean(dim=0).tolist()
    return dict(zip(('trajectory_nll', 'minADE_m', 'top1_ADE_m', 'minFDE_m', 'top1_FDE_m'), vals))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    plan = episode_plan()
    print('Collecting episode-disjoint nominal data', flush=True)
    train = dataset(plan, 'train')
    val = dataset(plan, 'validation')
    print('Train / validation', len(train), len(val), flush=True)
    train_loader = DataLoader(train, batch_size=256, shuffle=True)
    val_loader = DataLoader(val, batch_size=512)
    predictor = TrajectoryPredictor(num_modes=3, horizon=H, hist_len=HIST, dt=DT)
    opt = torch.optim.AdamW(predictor.model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best_val = math.inf
    weights = RESULTS / 'predictor.pt'
    metrics = []
    for epoch in range(1, EPOCHS+1):
        predictor.model.train()
        total = 0.
        for x,y in train_loader:
            opt.zero_grad()
            loss = multimodal_wta_nll_loss(*predictor.model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(predictor.model.parameters(), 2., error_if_nonfinite=True)
            opt.step()
            total += loss.item() * len(x)
        sched.step()
        entry = dict(epoch=epoch, train_loss=total / len(train), **validate(predictor.model,val_loader))
        metrics.append(entry)
        if entry['trajectory_nll'] < best_val:
            best_val = entry['trajectory_nll']
            predictor.save(weights)
        print(entry, flush=True)
    predictor = TrajectoryPredictor(weights_path=weights)
    best_entry = min(metrics, key=lambda v: v['trajectory_nll'])
    if validate(predictor.model, val_loader)['trajectory_nll'] != best_entry['trajectory_nll']:
        raise RuntimeError('Reloaded checkpoint differs from validation winner')
    path = RESULTS / 'calibration.npz'
    n = export_calibration(plan, predictor, path)
    metadata = dict(
        seed=SEED, episode_seeds=plan, train_windows=len(train), validation_windows=len(val),
        calibration_windows=n, dt_s=DT, history=HIST, horizon=H, modes=3,
        torch_version=torch.__version__, numpy_version=np.__version__, threads=torch.get_num_threads(),
        model_parameters=sum(p.numel() for p in predictor.model.parameters()),
        optimizer='AdamW', learning_rate=.0025, weight_decay=.0001, clip_grad=2.,
        schedule='cosine', batch_size=256, validation_batch_size=512, epochs=EPOCHS,
        train_val_anchors=dict(start=4,stop_exclusive=115,stride=2),
        calibration_anchors=dict(start=5,stop_exclusive=95,stride=3),
        objective='joint trajectory NLL / 15 + 0.5 minADE + 0.20 CE - 0.08 entropy(batch mean probabilities)',
        covariance='diagonal in the predicted local tangent frame of each mode and step',
        forecast_protocol='nominal scripted ego, fixed length including post-contact windows',
        selection='minimum validation trajectory NLL', best=best_entry, history_by_epoch=metrics,
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [weights,path]})
    (RESULTS/'training.json').write_text(json.dumps(metadata, indent=2, allow_nan=False)+'\n')
    print('Saved', weights, path, 'windows', n, 'best', best_entry, flush=True)


if __name__=='__main__':
    main()
