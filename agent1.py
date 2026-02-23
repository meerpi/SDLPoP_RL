"""PPO Agent for Prince of Persia Grid Environment"""
import os
import random
import time
from collections import deque
from dataclasses import dataclass

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import multiprocessing as mp
import tyro
from torch.distributions.categorical import Categorical

import env1


@dataclass
class Args:
    exp_name: str = os.path.basename(__file__)[:-len(".py")]
    seed: int = 1
    torch_deterministic: bool = True
    cuda: bool = True
    track: bool = False
    wandb_project_name: str = "principia"
    wandb_entity: str | None = None
    visual: bool = False

    env_id: str = "PoP_Grid"
    total_timesteps: int = 1_000_000_000
    num_envs: int = 8
    num_steps: int = 2048
    max_episode_steps: int = 10000
    framestack_warmup: int = 3
    start_room: int | None = None
    start_pos: int = 0

    learning_rate: float = 2.7e-4
    anneal_lr: bool = True
    gamma: float = 0.995
    gae_lambda: float = 0.95
    num_minibatches: int = 4
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.9
    clip_vloss: bool = True
    ent_coef: float = 0.05
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float | None = None

    log_interval: int = 1
    episode_log_interval: int = 10
    checkpoint_interval: int = 10
    checkpoint_path: str = ""
    eval_only: bool = False
    eval_episodes: int = 1

    batch_size: int = 0
    minibatch_size: int = 0
    num_iterations: int = 0


def make_env(visual_mode, max_steps, warmup_steps, start_room=None, start_pos=0):
    """Factory that returns a thunk creating a wrapped PoPEnv."""
    def thunk():
        e = env1.PoPEnv(headless=not visual_mode, visual_mode=visual_mode,
                        max_steps=max_steps, start_room=start_room, start_pos=start_pos)
        e = env1.FrameStackWrapper(e, n_frames=5, warmup_steps=warmup_steps)
        e = gym.wrappers.RecordEpisodeStatistics(e)
        return e
    return thunk


def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    """Orthogonal weight init with constant bias."""
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class Agent(nn.Module):
    """PPO actor-critic: CNN on grid + MLP on state + action history embedding."""
    def __init__(self, envs):
        super().__init__()
        n_actions = envs.single_action_space.n

        self.grid_net = nn.Sequential(
            layer_init(nn.Conv2d(60, 32, kernel_size=3, stride=1, padding=1)), nn.ReLU(),
            layer_init(nn.Conv2d(32, 64, kernel_size=3, stride=2)), nn.ReLU(),
            layer_init(nn.Conv2d(64, 64, kernel_size=3, stride=1)), nn.ReLU(),
            nn.Flatten(),
            layer_init(nn.Linear(64 * 2 * 12, 128)), nn.ReLU(),
        )

        self.state_net = nn.Sequential(
            layer_init(nn.Linear(13, 64)), nn.ReLU(),
            layer_init(nn.Linear(64, 64)), nn.ReLU(),
        )

        self.action_emb = nn.Embedding(n_actions, 8)
        self.action_net = nn.Sequential(layer_init(nn.Linear(5 * 8, 32)), nn.ReLU())

        self.extra_layer = nn.Sequential(layer_init(nn.Linear(224, 192), std=0.1), nn.ReLU())
        self.actor = nn.Sequential(
            layer_init(nn.Linear(192, 128)), nn.ReLU(),
            layer_init(nn.Linear(128, n_actions), std=0.01),
        )
        self.critic = layer_init(nn.Linear(192, 1), std=0.01)

    def _features(self, x):
        """Concatenate grid, state, and action-history features."""
        g = self.grid_net(x["grid"].float())
        s = self.state_net(x["state"].float())
        a = self.action_emb(x["action_history"].long()).view(x["action_history"].shape[0], -1)
        a = self.action_net(a)
        return self.extra_layer(torch.cat([g, s, a], dim=1))

    def get_value(self, x):
        """Critic forward pass."""
        return self.critic(self._features(x))

    def get_action_and_value(self, x, action=None):
        """Sample action (or evaluate given action) and return (action, logprob, entropy, value)."""
        f = self._features(x)
        probs = Categorical(logits=self.actor(f))
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(f)


if __name__ == "__main__":
    args = tyro.cli(Args)
    args.batch_size = args.num_envs * args.num_steps
    args.minibatch_size = args.batch_size // args.num_minibatches
    args.num_iterations = args.total_timesteps // args.batch_size
    run_name = f"{args.env_id}__{args.exp_name}__{args.seed}__{int(time.time())}"

    script_dir = os.path.dirname(os.path.abspath(__file__))
    runs_dir = os.path.join(script_dir, "runs", run_name)
    os.makedirs(runs_dir, exist_ok=True)

    if args.track:
        import wandb
        wandb.init(project=args.wandb_project_name, entity=args.wandb_entity,
                   sync_tensorboard=True, config=vars(args), name=run_name, save_code=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = args.torch_deterministic
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    mp.set_start_method("spawn", force=True)
    env_fns = [make_env(args.visual, args.max_episode_steps, args.framestack_warmup,
                        args.start_room, args.start_pos) for _ in range(args.num_envs)]
    if args.num_envs == 1:
        envs = gym.vector.SyncVectorEnv(env_fns)
    else:
        envs = gym.vector.AsyncVectorEnv(env_fns, context="spawn")

    agent = Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5)

    if args.checkpoint_path:
        ckpt = torch.load(args.checkpoint_path, map_location=device, weights_only=False)
        agent.load_state_dict(ckpt["model_state_dict"])
        if not args.eval_only and "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    # Storage
    grid_shape = envs.single_observation_space["grid"].shape
    state_shape = envs.single_observation_space["state"].shape
    act_hist_shape = envs.single_observation_space["action_history"].shape
    obs_grid = torch.zeros((args.num_steps, args.num_envs) + grid_shape, device=device)
    obs_state = torch.zeros((args.num_steps, args.num_envs) + state_shape, device=device)
    obs_act_hist = torch.zeros((args.num_steps, args.num_envs) + act_hist_shape, dtype=torch.int32, device=device)
    actions = torch.zeros((args.num_steps, args.num_envs), device=device)
    logprobs = torch.zeros((args.num_steps, args.num_envs), device=device)
    rewards = torch.zeros((args.num_steps, args.num_envs), device=device)
    dones = torch.zeros((args.num_steps, args.num_envs), device=device)
    values = torch.zeros((args.num_steps, args.num_envs), device=device)

    episode_returns, episode_lengths = deque(maxlen=100), deque(maxlen=100)
    ep_ret_sums = np.zeros(args.num_envs, dtype=np.float32)
    ep_len_sums = np.zeros(args.num_envs, dtype=np.int32)
    ep_count = 0
    metrics_keys = ["visited_rooms_count", "visited_tiles_count", "level", "room", "have_sword", "guard_hp", "guard_hp_max", "kid_sword_drawn"]
    last_infos = [dict() for _ in range(args.num_envs)]
    seen_rooms = set()  # globally track all room IDs ever visited

    global_step = 0
    start_time = time.time()
    next_obs_raw, _ = envs.reset(seed=args.seed)
    next_obs = {
        "grid": torch.tensor(next_obs_raw["grid"], device=device),
        "state": torch.tensor(next_obs_raw["state"], device=device),
        "action_history": torch.tensor(next_obs_raw["action_history"], dtype=torch.int32, device=device),
    }
    next_done = torch.zeros(args.num_envs, device=device)

    if args.eval_only:
        eval_returns = np.zeros(args.num_envs, dtype=np.float32)
        eval_lengths = np.zeros(args.num_envs, dtype=np.int32)
        done_count = 0
        while done_count < args.eval_episodes:
            with torch.no_grad():
                a, *_ = agent.get_action_and_value(next_obs)
            raw, rew, term, trunc, _ = envs.step(a.cpu().numpy())
            d = np.logical_or(term, trunc)
            eval_returns += rew
            eval_lengths += 1
            next_obs = {
                "grid": torch.tensor(raw["grid"], device=device),
                "state": torch.tensor(raw["state"], device=device),
                "action_history": torch.tensor(raw["action_history"], dtype=torch.int32, device=device),
            }
            for idx in np.where(d)[0]:
                done_count += 1
                print(f"eval ep_return={eval_returns[idx]:.2f} ep_length={eval_lengths[idx]}")
                eval_returns[idx] = 0.0
                eval_lengths[idx] = 0
                if done_count >= args.eval_episodes:
                    break
        envs.close()
        raise SystemExit(0)

    _state = {"envs": envs, "next_obs": next_obs, "next_done": next_done}

    def rebuild_envs():
        """Tear down dead subprocesses and spin up fresh envs."""
        print("  [CRASH DETECTED] Rebuilding environments... (this may take a moment)")
        import contextlib
        import io
        with contextlib.redirect_stderr(io.StringIO()):
            try:
                _state["envs"].close()
            except Exception:
                pass
        
        env_fns_new = [make_env(args.visual, args.max_episode_steps, args.framestack_warmup,
                                args.start_room, args.start_pos) for _ in range(args.num_envs)]
        if args.num_envs == 1:
            _state["envs"] = gym.vector.SyncVectorEnv(env_fns_new)
        else:
            _state["envs"] = gym.vector.AsyncVectorEnv(env_fns_new, context="spawn")
        
        raw, _ = _state["envs"].reset(seed=args.seed)
        _state["next_obs"] = {
            "grid": torch.tensor(raw["grid"], device=device),
            "state": torch.tensor(raw["state"], device=device),
            "action_history": torch.tensor(raw["action_history"], dtype=torch.int32, device=device),
        }
        _state["next_done"] = torch.zeros(args.num_envs, device=device)
        print("  [RECOVERY COMPLETE] Resuming training.")

    for iteration in range(1, args.num_iterations + 1):
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            optimizer.param_groups[0]["lr"] = frac * args.learning_rate

        envs = _state["envs"]
        ro_rooms = [set() for _ in range(args.num_envs)]
        ro_events = [[] for _ in range(args.num_envs)]

        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_grid[step] = next_obs["grid"]
            obs_state[step] = next_obs["state"]
            obs_act_hist[step] = next_obs["action_history"]
            dones[step] = next_done

            with torch.no_grad():
                values[step] = agent.get_value(next_obs).flatten()
                action, logprob, *_ = agent.get_action_and_value(next_obs)

            actions[step] = action
            logprobs[step] = logprob

            try:
                raw, rew, term, trunc, infos = envs.step(action.cpu().numpy())
            except (EOFError, ConnectionResetError, BrokenPipeError):
                print(f"  [CRASH] subprocess died at gs={global_step}, rebuilding...")
                rebuild_envs()
                envs = _state["envs"]
                next_obs = _state["next_obs"]
                next_done = _state["next_done"]
                rewards[step] = torch.zeros(args.num_envs, device=device)
                continue

            done_np = np.logical_or(term, trunc)
            rewards[step] = torch.tensor(rew, device=device)
            next_obs = {
                "grid": torch.tensor(raw["grid"], device=device),
                "state": torch.tensor(raw["state"], device=device),
                "action_history": torch.tensor(raw["action_history"], dtype=torch.int32, device=device),
            }
            next_done = torch.tensor(done_np, dtype=torch.float32, device=device)

            # Track room visits
            if "room" in infos:
                r_vals = infos["room"]
                for i in range(args.num_envs):
                    if r_vals[i] is not None:
                        ro_rooms[i].add(int(r_vals[i]))

            if "have_sword" in infos:
                s_vals = infos["have_sword"]
                for i in range(args.num_envs):
                    # Check if sword status changed from 0 to 1
                    # Note: last_infos stores the state from the PREVIOUS step
                    prev_s = last_infos[i].get("have_sword", 0)
                    if s_vals[i] == 1 and prev_s == 0:
                        ro_events[i].append("Sword")

            if "level" in infos:
                l_vals = infos["level"]
                for i in range(args.num_envs):
                    prev_l = last_infos[i].get("level", 1)
                    if l_vals[i] > prev_l:
                        ro_events[i].append(f"Lvl {prev_l}->{l_vals[i]}")


            if "guard_hp" in infos and "kid_sword_drawn" in infos:
                for i in range(args.num_envs):
                    ghp = infos["guard_hp"][i]
                    prev_ghp = last_infos[i].get("guard_hp", -1)
                    drawn = infos["kid_sword_drawn"][i]
                    prev_drawn = last_infos[i].get("kid_sword_drawn", 0)
                    if drawn == 1 and prev_drawn == 0:
                        ro_events[i].append("SwordDrawn")
                    if prev_ghp >= 0 and ghp >= 0 and ghp < prev_ghp:
                        ro_events[i].append("GuardHit")
                    if prev_ghp > 0 and ghp == 0:
                        ro_events[i].append("GuardDead")

            if np.any(done_np):
                for i in np.where(done_np)[0]:
                    has_sword_or_level = any("Sword" in ev or "Lvl" in ev or "Guard" in ev for ev in ro_events[i])
                    if has_sword_or_level:
                        ro_events[i].append("Done")

            for key in metrics_keys:
                if key in infos:
                    vals = infos[key]
                    if vals is not None:
                        for idx in range(args.num_envs):
                            if vals[idx] is not None:
                                last_infos[idx][key] = vals[idx]

            for idx in range(args.num_envs):
                rid = last_infos[idx].get("room")
                if rid is not None and rid not in seen_rooms:
                    seen_rooms.add(rid)
                    tc = last_infos[idx].get("visited_tiles_count", 0)
                    print(f"gs={global_step} env{idx} NEW room_id={rid} tiles={tc} total_rooms={len(seen_rooms)}")

            ep_ret_sums += rew
            ep_len_sums += 1
            if np.any(done_np):
                for idx in np.where(done_np)[0]:
                    er, el = float(ep_ret_sums[idx]), int(ep_len_sums[idx])
                    episode_returns.append(er)
                    episode_lengths.append(el)
                    ep_count += 1
                    if "final_info" in infos and infos["final_info"][idx] is not None:
                        for key in metrics_keys:
                            if key in infos["final_info"][idx]:
                                last_infos[idx][key] = infos["final_info"][idx][key]
                    ep_ret_sums[idx] = 0.0
                    ep_len_sums[idx] = 0

        print(f"\n[Rollout Log] gs={global_step}")
        for i in range(args.num_envs):
            r_list = sorted(list(ro_rooms[i]))
            ev_str = ", ".join(ro_events[i])
            if len(r_list) > 0 or len(ev_str) > 0:
                print(f"  Env {i}: Rooms {r_list} | Events: [{ev_str}]")

        with torch.no_grad():
            next_value = agent.get_value(next_obs).reshape(1, -1)
            advantages = torch.zeros_like(rewards)
            lastgaelam = 0.0
            for t in reversed(range(args.num_steps)):
                if t == args.num_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - dones[t + 1]
                    nextvalues = values[t + 1]
                delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
                advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            returns = advantages + values
        b_grid = obs_grid.reshape((-1,) + grid_shape)
        b_state = obs_state.reshape((-1,) + state_shape)
        b_act_hist = obs_act_hist.reshape((-1,) + act_hist_shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
        b_inds = np.arange(args.batch_size)
        clipfracs = []
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, args.batch_size, args.minibatch_size):
                mb = b_inds[start:start + args.minibatch_size]
                mb_obs = {"grid": b_grid[mb], "state": b_state[mb], "action_history": b_act_hist[mb]}
                _, newlp, entropy, newvalue = agent.get_action_and_value(mb_obs, b_actions[mb].long())
                ratio = (newlp - b_logprobs[mb]).exp()

                with torch.no_grad():
                    approx_kl = ((ratio - 1) - (newlp - b_logprobs[mb])).mean()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_adv = b_advantages[mb]
                if args.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss = torch.max(-mb_adv * ratio, -mb_adv * ratio.clamp(1 - args.clip_coef, 1 + args.clip_coef)).mean()

                newvalue = newvalue.view(-1)
                if args.clip_vloss:
                    v_unclip = (newvalue - b_returns[mb]) ** 2
                    v_clip = b_values[mb] + (newvalue - b_values[mb]).clamp(-args.clip_coef, args.clip_coef)
                    v_loss = 0.5 * torch.max(v_unclip, (v_clip - b_returns[mb]) ** 2).mean()
                else:
                    v_loss = 0.5 * ((newvalue - b_returns[mb]) ** 2).mean()

                loss = pg_loss - args.ent_coef * entropy.mean() + args.vf_coef * v_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()

            if args.target_kl is not None and approx_kl > args.target_kl:
                break
        y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
        var_y = np.var(y_true)
        explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
        fps = int(global_step / (time.time() - start_time))

        if args.log_interval > 0 and (iteration % args.log_interval == 0 or iteration == 1):
            print("-" * 50)
            print(f"iter={iteration}  gs={global_step}  fps={fps}  elapsed={int(time.time()-start_time)}s")
            print(f"  pg_loss={pg_loss.item():.4f}  v_loss={v_loss.item():.4f}  ent={entropy.mean().item():.4f}")
            print(f"  kl={approx_kl.item():.4f}  clipfrac={np.mean(clipfracs):.4f}  expl_var={explained_var:.4f}  lr={optimizer.param_groups[0]['lr']:.2e}")
            if episode_returns:
                print(f"  ep_ret_mean={np.mean(episode_returns):.2f}  ep_len_mean={np.mean(episode_lengths):.0f}")
        if iteration % args.checkpoint_interval == 0:
            path = os.path.join(runs_dir, f"ckpt_{iteration}.pt")
            torch.save({"iteration": iteration, "global_step": global_step,
                        "model_state_dict": agent.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict()}, path)
            print(f"  ckpt → {path}")

    envs.close()
