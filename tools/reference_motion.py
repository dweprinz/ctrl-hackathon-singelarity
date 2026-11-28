"""Reference-motion & teleop toolkit: BC warm-start, AMP style discriminator, and video comparison.

    python tools/reference_motion.py bc-train --demos demos.jsonl --out runs/bc/init
    python tools/reference_motion.py compare-video --ref human.mp4 --sim rollout/ --out strip.jpg
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import slab_policy as sp  # noqa: E402

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


# ---- 1. Demo loading & dataset construction
def load_demos(path):
    """Load episodes from JSON (list of episodes or {'episodes': [...]}) or JSONL (one episode per line)."""
    text = Path(path).read_text().strip()
    if not text:
        return []
    if Path(path).suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict) and "episodes" in data:
        data = data["episodes"]
    return list(data)


def build_dataset(episodes, with_history=False, bimanual=False, horizon=10, hands=1):
    """Convert demo episodes into float32 (obs, actions, next_obs) arrays using slab_policy.observation."""
    hands = int(hands)
    act_dim = 5 if bimanual else 4 * hands
    obs_list, act_list, next_list = [], [], []
    for raw_ep in episodes:
        if isinstance(raw_ep, dict):
            ep = raw_ep.get("steps", [])
            weight = float(raw_ep.get("retarget_weight", 1.0))
        else:
            ep = raw_ep
            weight = 1.0
        if not ep:
            continue
        repeats = max(1, int(round(weight)))
        ep_h = max(horizon, len(ep))
        prev_action = np.zeros(4, dtype=np.float32)
        prev_offset, prev_yaw, has_prev = np.zeros(2, dtype=np.float32), 0.0, False
        ep_obs, ep_act = [], []
        for idx, step in enumerate(ep):
            offset = np.array([step["along_cm"], step["across_cm"]], dtype=np.float32) / 100.0
            yaw = float(sp.wrap(np.radians(step["yaw_deg"])))
            left = float(step.get("sweeps_left", max(0.0, 1.0 - idx / ep_h)))
            if with_history:
                hist = (prev_action, offset - prev_offset, yaw - prev_yaw) if has_prev else (
                    np.zeros(4, dtype=np.float32), np.zeros(2, dtype=np.float32), 0.0)
            else:
                hist = None
            if not bimanual and hands == 2:
                if "action_8d" in step and step["action_8d"] is not None:
                    raw_act = np.asarray(step["action_8d"], dtype=np.float32).reshape(-1)
                else:
                    raw_act = np.asarray(step["action"], dtype=np.float32).reshape(-1)
                if len(raw_act) < act_dim:
                    raw_act = np.pad(raw_act, (0, act_dim - len(raw_act)), mode="constant", constant_values=0.0)
            else:
                raw_act = np.asarray(step["action"], dtype=np.float32).reshape(-1)
                if bimanual and len(raw_act) == 4:
                    raw_act = np.concatenate([raw_act, np.array([-1.0], dtype=np.float32)])
                elif len(raw_act) < act_dim:
                    raw_act = np.pad(raw_act, (0, act_dim - len(raw_act)), mode="constant", constant_values=0.0)
            action = np.clip(raw_act[:act_dim], -1.0, 1.0)
            ep_obs.append(sp.observation(offset, yaw, left, history=hist))
            ep_act.append(action)
            prev_action, prev_offset, prev_yaw, has_prev = action[:4].copy(), offset, yaw, True
        for _ in range(repeats):
            for i in range(len(ep_obs)):
                obs_list.append(ep_obs[i])
                act_list.append(ep_act[i])
                next_list.append(ep_obs[i + 1] if i + 1 < len(ep_obs) else ep_obs[i])
    if not obs_list:
        raise ValueError("No valid transitions found in demo file.")
    return np.stack(obs_list), np.stack(act_list), np.stack(next_list)


# ---- 2. Behavior cloning & RSL-RL / ArrayPolicy export
def make_mlp(in_dim, out_dim, hidden=(128, 128)):
    """ELU MLP matching slab_mjlab.runner_cfg() layer indexing: Linear(0), ELU(1), Linear(2), ELU(3), Linear(4)."""
    layers, d = [], in_dim
    for h in hidden:
        layers.extend([nn.Linear(d, h), nn.ELU()])
        d = h
    layers.append(nn.Linear(d, out_dim))
    return nn.Sequential(*layers)


def export_bc_policy(actor_mlp, obs_dim, act_dim, out_stem, init_std=0.6, lr=1e-3, meta=None):
    """Export both ArrayPolicy-compatible .npz and RSL-RL OnPolicyRunner-compatible .pt checkpoints."""
    out_stem = Path(out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    npz_path, pt_path = out_stem.with_suffix(".npz"), out_stem.with_suffix(".pt")
    linears = [m for m in actor_mlp if isinstance(m, nn.Linear)]
    arrays = {"layers": np.array(len(linears)), "std": np.full(act_dim, init_std, dtype=np.float32)}
    for i, layer in enumerate(linears):
        arrays[f"w{i}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(npz_path, **arrays)

    std_param = nn.Parameter(torch.full((act_dim,), float(init_std), dtype=torch.float32))
    critic_mlp = make_mlp(obs_dim, 1)
    actor_sd = {"distribution.std_param": std_param.detach().clone(),
                **{f"mlp.{k}": v.detach().cpu().clone() for k, v in actor_mlp.state_dict().items()}}
    critic_sd = {f"mlp.{k}": v.detach().cpu().clone() for k, v in critic_mlp.state_dict().items()}
    opt = torch.optim.Adam([std_param, *actor_mlp.parameters(), *critic_mlp.parameters()], lr=lr)
    torch.save({"actor_state_dict": actor_sd, "critic_state_dict": critic_sd,
                "optimizer_state_dict": opt.state_dict(), "iter": 0, "infos": meta or {}}, pt_path)
    return npz_path, pt_path


def bc_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    episodes = load_demos(args.demos)
    obs, act, _ = build_dataset(episodes, with_history=args.with_history, bimanual=args.bimanual,
                                horizon=args.horizon, hands=args.hands)
    obs_t, act_t = torch.from_numpy(obs), torch.from_numpy(act)
    obs_dim, act_dim = obs.shape[1], act.shape[1]
    mlp = make_mlp(obs_dim, act_dim)
    opt = torch.optim.Adam(mlp.parameters(), lr=args.lr)
    n, bs = len(obs_t), min(args.batch_size, len(obs_t))
    loss_val = 0.0
    for _ in range(args.epochs):
        perm = torch.randperm(n)
        for start in range(0, n, bs):
            idx = perm[start:start + bs]
            loss = nn.functional.mse_loss(mlp(obs_t[idx]), act_t[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_val = float(loss.item())
    npz_path, pt_path = export_bc_policy(
        mlp, obs_dim, act_dim, args.out, init_std=args.init_std, lr=args.lr,
        meta={"source": "bc-train", "demos": str(args.demos), "samples": n, "mse": loss_val,
              "with_history": args.with_history, "bimanual": args.bimanual, "hands": args.hands})
    print(f"bc-train: {len(episodes)} eps, {n} steps ({obs_dim}->{act_dim}), mse={loss_val:.5f} -> {npz_path}, {pt_path}")


# ---- 3. AMP Style Discriminator (Peng et al. 2021)
class StyleDiscriminator(nn.Module):
    """LSGAN discriminator D(obs_t, action_t, obs_next) with R1 gradient penalty and AMP style reward."""

    def __init__(self, obs_dim, act_dim, hidden=(128, 128)):
        super().__init__()
        self.net = make_mlp(2 * obs_dim + act_dim, 1, hidden=hidden)

    def forward(self, obs, action, next_obs):
        x = torch.cat([obs, action, next_obs], dim=-1)
        return self.net(x).squeeze(-1)

    def gradient_penalty(self, obs, action, next_obs):
        x = torch.cat([obs, action, next_obs], dim=-1).detach().requires_grad_(True)
        d = self.net(x).squeeze(-1)
        grad = torch.autograd.grad(d.sum(), x, create_graph=True)[0]
        return 0.5 * grad.pow(2).sum(dim=-1).mean()

    def loss(self, expert_batch, policy_batch, gp_weight=5.0):
        d_exp = self(*expert_batch)
        d_pol = self(*policy_batch)
        lsgan = 0.5 * (d_exp - 1.0).pow(2).mean() + 0.5 * (d_pol + 1.0).pow(2).mean()
        gp = self.gradient_penalty(*expert_batch) if gp_weight > 0 else d_exp.new_tensor(0.0)
        total = lsgan + gp_weight * gp
        return total, {"lsgan": float(lsgan.item()), "gp": float(gp.item()),
                       "d_exp": float(d_exp.mean().item()), "d_pol": float(d_pol.mean().item())}

    @torch.no_grad()
    def amp_reward(self, obs, action, next_obs):
        d = self(obs, action, next_obs)
        return torch.clamp(1.0 - 0.25 * (d - 1.0).pow(2), min=0.0)


def _extract_obs(obs, obs_key="actor"):
    return obs[obs_key] if hasattr(obs, "__getitem__") and not isinstance(obs, torch.Tensor) else obs


class AMPWrapper:
    """Wrap an RSL-RL VecEnv (e.g. SlabBatch) with Peng et al. (2021) AMP style reward & discriminator updates."""

    def __init__(self, env, demos_path, style_weight=0.3, update_every=5, batch_size=256, buffer_size=8192,
                 disc_lr=1e-4, gp_weight=5.0, obs_key="actor", with_history=None, bimanual=None, horizon=None,
                 hands=None):
        self.env = env
        self.device = torch.device(getattr(env, "device", "cpu"))
        self.style_weight, self.update_every = float(style_weight), max(1, int(update_every))
        self.batch_size, self.buffer_size, self.gp_weight, self.obs_key = int(batch_size), int(buffer_size), float(gp_weight), obs_key
        use_hist = getattr(env, "with_history", False) if with_history is None else bool(with_history)
        use_bi = getattr(env, "bimanual", getattr(env, "num_actions", 4) == 5) if bimanual is None else bool(bimanual)
        use_hands = getattr(env, "hands", 2 if getattr(env, "num_actions", 4) == 8 else 1) if hands is None else int(hands)
        ep_h = getattr(env, "horizon", getattr(env, "max_episode_length", 10)) if horizon is None else int(horizon)

        obs_np, act_np, nxt_np = build_dataset(load_demos(demos_path), with_history=use_hist, bimanual=use_bi,
                                               horizon=ep_h, hands=use_hands)
        self.demo_obs = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)
        self.demo_act = torch.as_tensor(act_np, dtype=torch.float32, device=self.device)
        self.demo_nxt = torch.as_tensor(nxt_np, dtype=torch.float32, device=self.device)
        obs_dim, act_dim = self.demo_obs.shape[1], self.demo_act.shape[1]

        self.disc = StyleDiscriminator(obs_dim, act_dim).to(self.device)
        self.disc_opt = torch.optim.Adam(self.disc.parameters(), lr=disc_lr)
        self._buf_obs = torch.zeros((self.buffer_size, obs_dim), dtype=torch.float32, device=self.device)
        self._buf_act = torch.zeros((self.buffer_size, act_dim), dtype=torch.float32, device=self.device)
        self._buf_nxt = torch.zeros((self.buffer_size, obs_dim), dtype=torch.float32, device=self.device)
        self._buf_ptr = self._buf_len = self._steps = 0
        self._last_obs = None
        self._last_metrics = {"disc_loss": 0.0, "d_exp": 0.0, "d_pol": 0.0}

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _push_buffer(self, obs, act, nxt):
        n = obs.shape[0]
        if n == 0:
            return
        if n >= self.buffer_size:
            obs, act, nxt, n = obs[-self.buffer_size:], act[-self.buffer_size:], nxt[-self.buffer_size:], self.buffer_size
        with torch.inference_mode(False):
            idx = (torch.arange(n, device=self.device) + self._buf_ptr) % self.buffer_size
            self._buf_obs[idx] = obs.detach().clone()
            self._buf_act[idx] = act.detach().clone()
            self._buf_nxt[idx] = nxt.detach().clone()
            self._buf_ptr = (self._buf_ptr + n) % self.buffer_size
            self._buf_len = min(self.buffer_size, self._buf_len + n)

    def _update_discriminator(self):
        with torch.inference_mode(False), torch.enable_grad():
            bs = min(self.batch_size, self._buf_len)
            e_idx = torch.randint(len(self.demo_obs), (bs,), device=self.device)
            p_idx = torch.randint(self._buf_len, (bs,), device=self.device)
            exp = (self.demo_obs[e_idx].clone(), self.demo_act[e_idx].clone(), self.demo_nxt[e_idx].clone())
            pol = (self._buf_obs[p_idx].clone(), self._buf_act[p_idx].clone(), self._buf_nxt[p_idx].clone())
            loss, metrics = self.disc.loss(exp, pol, gp_weight=self.gp_weight)
            self.disc_opt.zero_grad()
            loss.backward()
            self.disc_opt.step()
            self._last_metrics = {"disc_loss": float(loss.item()), "d_exp": metrics["d_exp"], "d_pol": metrics["d_pol"]}

    def get_observations(self):
        obs = self.env.get_observations()
        self._last_obs = _extract_obs(obs, self.obs_key).detach()
        return obs

    def reset(self):
        out = self.env.reset()
        obs = out[0] if isinstance(out, tuple) else out
        self._last_obs = _extract_obs(obs, self.obs_key).detach()
        return out

    def step(self, actions):
        prev_obs = self._last_obs if self._last_obs is not None else _extract_obs(self.env.get_observations(), self.obs_key).detach()
        next_td, r_task, done, extras = self.env.step(actions)
        next_obs = _extract_obs(next_td, self.obs_key).detach()
        act = actions.detach().to(self.device, dtype=torch.float32).clamp(-1.0, 1.0)
        r_amp = self.disc.amp_reward(prev_obs, act, next_obs)
        reward = (1.0 - self.style_weight) * r_task + self.style_weight * r_amp

        keep = ~done.bool()
        if bool(keep.any()):
            self._push_buffer(prev_obs[keep], act[keep], next_obs[keep])
        else:
            self._push_buffer(prev_obs, act, next_obs)

        self._steps += 1
        if self._steps % self.update_every == 0 and self._buf_len >= min(self.batch_size, 16):
            self._update_discriminator()

        log = extras.setdefault("log", {})
        log["amp/style_reward"] = r_amp.mean()
        log["amp/disc_loss"] = torch.tensor(self._last_metrics["disc_loss"], device=self.device)
        log["amp/disc_demo_score"] = torch.tensor(self._last_metrics["d_exp"], device=self.device)
        log["amp/disc_policy_score"] = torch.tensor(self._last_metrics["d_pol"], device=self.device)
        self._last_obs = next_obs
        return next_td, reward.to(r_task.dtype), done, extras


# ---- 4. Reference video vs. MuJoCo rollout comparison strip
def _load_keyframes(source, count):
    """Extract `count` evenly spaced RGB PIL Images from a frame folder or video (.mp4/.mov)."""
    from PIL import Image

    src = Path(source)
    if src.is_dir():
        files = sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not files:
            raise FileNotFoundError(f"No image frames found in {src}")
        indices = np.linspace(0, len(files) - 1, count).round().astype(int)
        return [Image.open(files[i]).convert("RGB") for i in indices]

    try:
        import imageio.v3 as iio
        frames = list(iio.imiter(src))
        if frames:
            indices = np.linspace(0, len(frames) - 1, count).round().astype(int)
            return [Image.fromarray(frames[i]).convert("RGB") for i in indices]
    except Exception:
        pass

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(f"Cannot decode video {src}: imageio video backend unavailable and ffmpeg not found.")
    with tempfile.TemporaryDirectory() as tmp:
        out_pat = str(Path(tmp) / "f_%05d.png")
        subprocess.run([ffmpeg, "-v", "error", "-i", str(src), out_pat], check=True)
        files = sorted(Path(tmp).glob("f_*.png"))
        if not files:
            raise RuntimeError(f"ffmpeg extracted 0 frames from {src}")
        indices = np.linspace(0, len(files) - 1, count).round().astype(int)
        return [Image.open(files[i]).convert("RGB") for i in indices]


def compare_video(args):
    from PIL import Image, ImageDraw

    ref_frames = _load_keyframes(args.ref, args.frames)
    sim_frames = _load_keyframes(args.sim, args.frames)
    cell_w, cell_h, header_h, pad = args.width, args.height, 26, 8
    sheet_w = 2 * cell_w + 3 * pad
    sheet_h = header_h + args.frames * (cell_h + pad) + pad
    canvas = Image.new("RGB", (sheet_w, sheet_h), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, 6), f"Reference: {Path(args.ref).name}", fill=(240, 240, 240))
    draw.text((cell_w + 2 * pad + 4, 6), f"MuJoCo: {Path(args.sim).name}", fill=(240, 240, 240))
    for i, (rf, sf) in enumerate(zip(ref_frames, sim_frames)):
        y = header_h + pad + i * (cell_h + pad)
        pct = int(round(100 * i / max(1, args.frames - 1)))
        for col, img in enumerate((rf, sf)):
            x = pad + col * (cell_w + pad)
            canvas.paste(img.resize((cell_w, cell_h), Image.Resampling.LANCZOS), (x, y))
            draw.rectangle([x, y, x + 64, y + 18], fill=(0, 0, 0))
            draw.text((x + 5, y + 3), f"t={pct:3d}%", fill=(255, 255, 255))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, quality=92)
    print(f"compare-video: saved {args.frames} side-by-side pairs ({sheet_w}x{sheet_h}) -> {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="command", required=True)

    bc = sub.add_parser("bc-train", help="Train ELU (128,128) BC policy and export .npz + RSL-RL .pt")
    bc.add_argument("--demos", required=True, help="JSON or JSONL file of teleop episodes")
    bc.add_argument("--out", required=True, help="Output path stem (writes <out>.npz and <out>.pt)")
    bc.add_argument("--with-history", action="store_true", help="Use 12-dim history-augmented observations")
    bc.add_argument("--bimanual", action="store_true", help="Use 5-dim bimanual actions")
    bc.add_argument("--hands", type=int, choices=(1, 2), default=1, help="Number of hands (2: 8-dim independent actions)")
    bc.add_argument("--horizon", type=int, default=10)
    bc.add_argument("--epochs", type=int, default=200)
    bc.add_argument("--batch-size", type=int, default=64)
    bc.add_argument("--lr", type=float, default=1e-3)
    bc.add_argument("--init-std", type=float, default=0.6)
    bc.add_argument("--seed", type=int, default=0)
    bc.set_defaults(func=bc_train)

    cv = sub.add_parser("compare-video", help="Stitch labeled side-by-side reference vs. MuJoCo contact sheet")
    cv.add_argument("--ref", required=True, help="Reference video (.mp4/.mov) or frame folder")
    cv.add_argument("--sim", required=True, help="MuJoCo rollout video or frame folder")
    cv.add_argument("--out", required=True, help="Output contact sheet .jpg")
    cv.add_argument("--frames", type=int, default=6)
    cv.add_argument("--width", type=int, default=320)
    cv.add_argument("--height", type=int, default=240)
    cv.set_defaults(func=compare_video)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
