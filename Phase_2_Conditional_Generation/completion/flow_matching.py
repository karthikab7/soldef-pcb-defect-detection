"""Small pixel-space conditional flow model; no claim of pretrained quality.

Linear conditional path x_t=(1-t)x_0+t*x_1, velocity target x_1-x_0.
Reference: Lipman et al., https://arxiv.org/abs/2210.02747, sections 3–4.
Context is observed RGB outside a masked region, not an assumed healthy PCB.
"""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.GroupNorm(8, b), nn.SiLU())


class Velocity(nn.Module):
    def __init__(self, width=32):
        super().__init__()
        self.enc = block(11, width)  # noisy RGB, context RGB, four class masks, time
        self.mid = block(width, width * 2)
        self.deep = block(width * 2, width * 4)
        self.up1 = block(width * 6, width * 2)
        self.up2 = block(width * 3, width)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x, t, context, class_masks):
        time = t.reshape(-1, 1, 1, 1).expand(x.shape[0], 1, *x.shape[-2:])
        a = self.enc(torch.cat([x, context, class_masks, time], 1))
        b = self.mid(F.avg_pool2d(a, 2))
        c = self.deep(F.avg_pool2d(b, 2))
        d = self.up1(torch.cat([F.interpolate(c, size=b.shape[-2:], mode='nearest'), b], 1))
        return self.out(self.up2(torch.cat([F.interpolate(d, size=a.shape[-2:], mode='nearest'), a], 1)))


def tensors(crops, row, device):
    def rgb(key):
        a = np.array(Image.open(Path(crops) / row[key]).convert('RGB'))
        return torch.from_numpy(a).permute(2, 0, 1).float().div(127.5).sub(1).to(device)
    mask = torch.from_numpy(np.array(Image.open(Path(crops) / row['mask'])) > 0).float().to(device)
    cond = torch.zeros(4, *mask.shape, device=device)
    cond[row['class_id'] - 1] = mask
    return rgb('image'), rgb('context'), cond, mask.unsqueeze(0)


def loss_for(model, target, context, classes, mask, generator=None):
    noise = torch.randn(target.shape, device=target.device, generator=generator)
    t = torch.rand(target.shape[0], device=target.device, generator=generator)
    tx = t[:, None, None, None]
    x = (1 - tx) * noise + tx * target
    pred = model(x * mask + context * (1 - mask), t, context, classes)
    return (((pred - (target - noise)) ** 2) * mask).sum() / (3 * mask.sum()).clamp_min(1)


def train(crops, output, steps=2000, seed=20260820, device='cuda'):
    crops, output = Path(crops), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((crops / 'manifest.json').read_text())
    torch.manual_seed(seed)
    model = Velocity().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(seed)
    checkpoint = output / 'last.pt'
    start = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        if saved['manifest'] != manifest or saved['seed'] != seed:
            raise ValueError('Checkpoint belongs to another fold/configuration')
        model.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        rng.bit_generator.state = saved['numpy_rng']
        torch.set_rng_state(saved['torch_rng'].cpu())
        if device == 'cuda':
            torch.cuda.set_rng_state_all([v.cpu() for v in saved['cuda_rng']])
        start = saved['steps']
    mode = 'a' if start else 'w'
    with (output / 'loss.csv').open(mode) as log:
        if not start:
            log.write('step,loss\n')
        for step in range(start, steps):
            rows = [manifest['rows'][int(rng.integers(len(manifest['rows'])))] for _ in range(2)]
            batch = [torch.stack(v) for v in zip(*(tensors(crops, row, device) for row in rows))]
            loss = loss_for(model, *batch)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite flow-matching loss')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            log.write(f'{step + 1},{loss.item()}\n')
            if (step + 1) % 100 == 0 or step + 1 == steps:
                log.flush()
                state = {'model': model.state_dict(), 'optimizer': opt.state_dict(),
                         'steps': step + 1, 'seed': seed, 'manifest': manifest,
                         'numpy_rng': rng.bit_generator.state, 'torch_rng': torch.get_rng_state(),
                         'cuda_rng': torch.cuda.get_rng_state_all() if device == 'cuda' else []}
                temp = checkpoint.with_suffix('.tmp')
                torch.save(state, temp)
                temp.replace(checkpoint)
                print(f'Flow matching {step + 1}/{steps}: loss={loss.item():.5f}', flush=True)
    return model.eval()


@torch.no_grad()
def sample(model, crops, row, seed, steps=40, device='cuda'):
    _, context, classes, mask = tensors(crops, row, device)
    context, classes, mask = [v.unsqueeze(0) for v in (context, classes, mask)]
    generator = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn(context.shape, device=device, generator=generator)
    x = x * mask + context * (1 - mask)
    # Explicit midpoint integration, clamping only after solving the ODE.
    for k in range(steps):
        t = torch.tensor([k / steps], device=device)
        v = model(x, t, context, classes) * mask
        mid = x + v / (2 * steps)
        v_mid = model(mid, t + 0.5 / steps, context, classes) * mask
        x = x + v_mid / steps
    x = x.clamp(-1, 1)
    return Image.fromarray(((x[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().astype(np.uint8))
