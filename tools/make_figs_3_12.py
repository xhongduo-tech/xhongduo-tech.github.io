#!/usr/bin/env python3
"""第 3.12 章，REINFORCE 和 PPO 在 CartPole-v1 上的配对实验。
python tools/make_figs_3_12.py
追加 --no-clip 可单独重跑去掉比值裁剪的对照，不覆盖原图。
Python 3.12，PyTorch 2.16.0，NumPy 2.3.5，Gymnasium 1.4.0，CPU 单线程。
目标是本回合前 500 步内的未折扣总奖励。达到时限即完成这项计分任务。
"""
import argparse
from pathlib import Path
import statistics

import gymnasium as gym
import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[1] / "content/book/3-12/figs"
SEEDS = (0, 1, 2, 3, 4)
BATCH = 8
EVERY = 4
UPDATES = 32


def network(outputs):
    return nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, outputs))


@torch.no_grad()
def play(env, actor, start, rng=None):
    obs, _ = env.reset(seed=start)
    rows = []
    while True:
        x = torch.tensor(obs, dtype=torch.float32)
        logits = actor(x)
        if rng is None:
            action = int(logits.argmax())
        else:
            action = int(torch.rand((), generator=rng) < logits.softmax(0)[1])
        obs, reward, terminated, truncated, _ = env.step(action)
        rows.append((x, action, float(reward)))
        if terminated or truncated:
            return rows


def targets(episode, critic, ppo):
    x, actions, rewards = zip(*episode)
    x = torch.stack(x)
    with torch.no_grad():
        values = critic(x).squeeze(1) if ppo else torch.zeros(len(x))
    # γ=1，λ=1 且 V=0 给出 REINFORCE 的逐步剩余回报。
    # PPO 在回合内用 GAE，终点之后不记奖励或价值。
    lam = .95 if ppo else 1.
    adv = torch.empty_like(values)
    tail = next_v = 0.
    for t in reversed(range(len(x))):
        td = rewards[t]+next_v-values[t]
        tail = td+lam*tail
        adv[t] = tail
        next_v = values[t]
    return x, torch.tensor(actions), adv, adv+values


def logp(policy, x, a):
    return policy(x).log_softmax(1).gather(1, a[:, None]).squeeze(1)


def learn(episodes, actor, critic, pi_opt, v_opt, ppo, *, clip=True):
    parts = [targets(ep, critic, ppo) for ep in episodes]
    x, actions, adv, ret = [torch.cat(group) for group in zip(*parts)]
    if not ppo:
        pi_opt.zero_grad(set_to_none=True)
        loss = -(logp(actor, x, actions)*adv).sum()/len(episodes)
        loss.backward()
        pi_opt.step()
        return
    previous = logp(actor, x, actions).detach()
    adv = (adv-adv.mean()) / (adv.std(correction=0)+1e-8)
    for _ in range(4):
        for ix in torch.randperm(len(x)).split(128):
            ratio = (logp(actor, x[ix], actions[ix])-previous[ix]).exp()
            reward = ratio*adv[ix]
            if clip:
                reward = torch.minimum(reward, ratio.clamp(.8, 1.2)*adv[ix])
            pi_opt.zero_grad(set_to_none=True)
            (-reward.mean()).backward()
            pi_opt.step()
            v_opt.zero_grad(set_to_none=True)
            F.mse_loss(critic(x[ix]).squeeze(1), ret[ix]).backward()
            v_opt.step()


def train(seed, ppo, *, clip=True):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    env = gym.make("CartPole-v1")
    actor = network(2)
    critic = network(1)
    pi_opt = torch.optim.Adam(actor.parameters(), lr=.003 if ppo else .01)
    v_opt = torch.optim.Adam(critic.parameters(), lr=.005)
    total = 0
    curve = []
    try:
        for i in range(UPDATES+1):
            if i % EVERY == 0:
                checks = [len(play(env, actor, 80000+j)) for j in range(10)]
                curve.append(statistics.mean(checks))
            if i == UPDATES:
                break
            batch = [play(env, actor, seed*1000+i*BATCH+j, rng) for j in range(BATCH)]
            total += sum(map(len, batch))
            learn(batch, actor, critic, pi_opt, v_opt, ppo, clip=clip)
    finally:
        env.close()
    name = ("PPO" if clip else "无裁剪对照") if ppo else "REINFORCE"
    print(name, seed, "训练步数", total, "验证", curve, flush=True)
    return curve


def draw(histories):
    pieces = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 490" style="min-width:0" '
              'role="img" aria-label="五次训练在相同的十个初始状态上验证，曲线为均值、竖线为最小值到最大值">']

    def label(x, y, s):
        pieces.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:32px">{s}</text>')

    def height(v):
        return 389 - v*.63

    for value in (0, 125, 250, 375, 500):
        y = height(value)
        pieces.append(f'<path d="M89 {y}H700" class="axis"/>')
        label(44, y+10, value)
    for i in range(0, UPDATES+1, 2*EVERY):
        label(112+70*i/EVERY, 429, i*BATCH)
    label(385, 476, "已训练回合数")
    for n, (name, color, values) in enumerate(zip(("REINFORCE", "PPO"), ("mk-b", "mk-w"), histories)):
        x = 148+n*322
        pieces.append(f'<circle cx="{x}" cy="28" r="11" class="{color}"/>')
        label(x+(124 if n == 0 else 63), 39, name)
        prev = None
        for j, rows in enumerate(zip(*values)):
            x = 112+70*j
            avg = statistics.mean(rows)
            y = height(avg)
            # 两列范围稍错开，均值点在实际横坐标上。
            bar = x+(-5 if n == 0 else 5)
            pieces.append(f'<rect x="{bar-2}" y="{height(max(rows))}" width="4" '
                          f'height="{height(min(rows))-height(max(rows))}" class="{color}" opacity=".52"/>')
            if prev is not None:
                a, b = prev
                pieces.append(f'<path d="M{a} {b-2.5}L{x} {y-2.5}v5L{a} {b+2.5}Z" class="{color}"/>')
            pieces.append(f'<circle cx="{x}" cy="{y}" r="8" class="{color}"/>')
            prev = x, y
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cartpole.svg").write_text("".join(pieces)+"</svg>\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-clip", action="store_true",
                        help="保留 PPO 的其余设定，仅去掉概率比裁剪，打印五次训练记录")
    args = parser.parse_args()
    torch.set_num_threads(1)
    all_runs = []
    methods = (True,) if args.no_clip else (False, True)
    for use_ppo in methods:
        runs = [train(seed, use_ppo, clip=not args.no_clip) for seed in SEEDS]
        for j, rows in enumerate(zip(*runs)):
            print("回合、平均、样本方差、最小、最大", j*EVERY*BATCH,
                  round(statistics.mean(rows), 2), round(statistics.variance(rows), 2),
                  min(rows), max(rows))
        all_runs.append(runs)
    if not args.no_clip:
        draw(all_runs)
