"""
CMPE 258 - CPU latency and memory for both detectors
=====================================================

Times one 4-second utterance (64,600 samples, the official AASIST input)
through each detector on CPU, and reports model size and process memory.

Run in Colab on a CPU runtime: Runtime > Change runtime type > CPU.
It needs no Drive files and no GPU. First run downloads the official
ASVspoof 5 repo (with the AASIST weights) and XLS-R 300M, about 1.3 GB.

  PART 0  machine: CPU, threads, library versions
  PART 1  AASIST: parameters, weight-file size, latency, memory
  PART 2  XLS-R 300M + layer-weighted head: same, with the head timed separately
  PART 3  summary table, saved to 258_latency_memory.csv

What is timed is the same computation the scoring pipelines run:
  AASIST: raw waveform -> model -> 2 logits
  XLS-R:  waveform -> feature normalisation -> XLS-R (all 25 hidden states)
          -> per-layer mean and std pooling -> layer-weighted head -> 2 logits

The head is the LayerWeightedHead from baselines/zahira_ssl.py. If a trained
head checkpoint path is given in HEAD_CHECKPOINT it is loaded; otherwise the
head is randomly initialised. Timing does not depend on the weight values.

Audio content does not change the amount of computation for either model, so
the input is random noise of the right length. Latency is batch size 1, the
deployment case (one call at a time), after warm-up runs.
"""

import gc
import importlib.util
import json
import os
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

# ------------------------------------------------------------------- config
REPO_DIR = '/content/asvspoof5'
XLSR_NAME = 'facebook/wav2vec2-xls-r-300m'
HEAD_CHECKPOINT = None          # optional path to one of Zahira's trained head files
OUT_CSV = '/content/258_latency_memory.csv'

CUT = 64600                     # 4.04 s at 16 kHz, official AASIST crop
SR = 16000
WARMUP = 5
RUNS = 30
SEED = 258


# ---------------------------------------------------------------- helpers
def rss_mb():
    """Current resident memory of this process, in MB."""
    try:
        with open('/proc/self/status') as fh:
            for line in fh:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float('nan')


def peak_rss_mb():
    """Highest resident memory so far in this process, in MB (Linux reports KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def n_params(module):
    return sum(p.numel() for p in module.parameters())


def time_it(fn, warmup=WARMUP, runs=RUNS):
    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            fn()
            times.append(1000 * (time.perf_counter() - t0))
    t = np.array(times)
    return {'median_ms': float(np.median(t)), 'p90_ms': float(np.percentile(t, 90)),
            'min_ms': float(t.min()), 'runs': runs}


def fmt(r):
    return f'median {r["median_ms"]:8.1f} ms   p90 {r["p90_ms"]:8.1f} ms   min {r["min_ms"]:8.1f} ms'


# ----------------------------------------------------------------- models
class LayerWeightedHead(nn.Module):
    """Copied from baselines/zahira_ssl.py so this script runs on its own."""

    def __init__(self, num_layers, feature_dim):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.classifier = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 2),
        )

    def forward(self, features):
        weights = torch.softmax(self.layer_weights, dim=0)
        pooled = (features * weights[None, :, None]).sum(dim=1)
        return self.classifier(pooled)


def load_aasist():
    if not os.path.exists(REPO_DIR):
        subprocess.run(['git', 'clone', '--depth', '1',
                        'https://github.com/asvspoof-challenge/asvspoof5.git', REPO_DIR], check=True)
    base = os.path.join(REPO_DIR, 'Baseline-AASIST')
    spec = importlib.util.spec_from_file_location('aasist_model', os.path.join(base, 'models', 'AASIST.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = json.load(open(os.path.join(base, 'config', 'AASIST_ASVspoof5.conf')))['model_config']
    net = module.Model(config)
    weights = os.path.join(base, 'models', 'weights', 'AASIST', 'best.pth')
    net.load_state_dict(torch.load(weights, map_location='cpu'))
    return net.eval(), weights


# ------------------------------------------------------------------- parts
def part0():
    print('PART 0. MACHINE')
    print('===============')
    cpu = platform.processor() or 'unknown'
    try:
        with open('/proc/cpuinfo') as fh:
            names = [l.split(':', 1)[1].strip() for l in fh if l.startswith('model name')]
        if names:
            cpu = names[0]
    except OSError:
        pass
    info = {'cpu': cpu, 'logical_cpus': os.cpu_count(), 'torch_threads': torch.get_num_threads(),
            'torch': torch.__version__, 'python': sys.version.split()[0],
            'cuda_available': torch.cuda.is_available()}
    for k, v in info.items():
        print(f'  {k:<16} {v}')
    if torch.cuda.is_available():
        print('  [NOTE] a GPU is attached. Everything below still runs on CPU.')
    return info


def part1(x):
    print('\n\nPART 1. AASIST (released ASVspoof 5 checkpoint)')
    print('===============================================')
    before = rss_mb()
    net, wpath = load_aasist()
    after = rss_mb()
    lat = time_it(lambda: net(x))
    with torch.inference_mode():
        res = net(x)
    out = res[1] if isinstance(res, tuple) else res
    ok = tuple(out.shape) == (1, 2)
    row = {'detector': 'AASIST', 'component': 'full model',
           'params_M': n_params(net) / 1e6,
           'weights_file_MB': os.path.getsize(wpath) / 2**20,
           'load_RSS_increase_MB': after - before,
           **lat, 'peak_RSS_so_far_MB': peak_rss_mb()}
    print(f'  parameters        {row["params_M"]:.3f} M')
    print(f'  weight file       {row["weights_file_MB"]:.1f} MB')
    print(f'  memory on load    +{row["load_RSS_increase_MB"]:.0f} MB resident')
    print(f'  latency (1 x 4 s) {fmt(lat)}')
    print(f'  output shape check: {"PASS" if ok else "FAIL"} {tuple(out.shape)}')
    del net
    gc.collect()
    return [row]


def part2(x):
    print('\n\nPART 2. XLS-R 300M (frozen) + layer-weighted head')
    print('=================================================')
    from transformers import AutoFeatureExtractor, AutoModel
    before = rss_mb()
    extractor = AutoFeatureExtractor.from_pretrained(XLSR_NAME)
    model = AutoModel.from_pretrained(XLSR_NAME, output_hidden_states=True).eval()
    after = rss_mb()
    hidden = int(model.config.hidden_size)
    layers = int(model.config.num_hidden_layers) + 1
    head = LayerWeightedHead(layers, 2 * hidden).eval()
    loaded = 'random init'
    if HEAD_CHECKPOINT and os.path.exists(HEAD_CHECKPOINT):
        state = torch.load(HEAD_CHECKPOINT, map_location='cpu')
        state = state.get('state_dict', state.get('model', state)) if isinstance(state, dict) else state
        head.load_state_dict(state)
        loaded = os.path.basename(HEAD_CHECKPOINT)
    print(f'  head weights: {loaded}  (timing does not depend on them)')

    wav = x.squeeze(0).numpy()

    def features():
        inp = extractor(wav, sampling_rate=SR, return_tensors='pt').input_values
        hs = model(inp, output_hidden_states=True).hidden_states
        return torch.stack([torch.cat([h.mean(dim=1), h.std(dim=1, unbiased=False)], dim=-1)
                            for h in hs], dim=1)              # (1, layers, 2*hidden)

    with torch.inference_mode():
        feats = features()
        ok = tuple(feats.shape) == (1, layers, 2 * hidden) and tuple(head(feats).shape) == (1, 2)
    lat_full = time_it(lambda: head(features()))
    lat_head = time_it(lambda: head(feats), warmup=20, runs=200)

    xlsr_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20
    rows = [
        {'detector': 'XLS-R', 'component': 'full pipeline (backbone + pooling + head)',
         'params_M': (n_params(model) + n_params(head)) / 1e6,
         'weights_file_MB': xlsr_mb + sum(p.numel() * 4 for p in head.parameters()) / 2**20,
         'load_RSS_increase_MB': after - before, **lat_full, 'peak_RSS_so_far_MB': peak_rss_mb()},
        {'detector': 'XLS-R', 'component': 'head only',
         'params_M': n_params(head) / 1e6,
         'weights_file_MB': sum(p.numel() * 4 for p in head.parameters()) / 2**20,
         'load_RSS_increase_MB': np.nan, **lat_head, 'peak_RSS_so_far_MB': peak_rss_mb()},
    ]
    print(f'  backbone params   {n_params(model) / 1e6:.1f} M   head params {n_params(head) / 1e6:.3f} M')
    print(f'  weights (fp32)    {rows[0]["weights_file_MB"]:.0f} MB')
    print(f'  memory on load    +{rows[0]["load_RSS_increase_MB"]:.0f} MB resident')
    print(f'  full pipeline     {fmt(lat_full)}')
    print(f'  head only         {fmt(lat_head)}')
    print(f'  shape check: {"PASS" if ok else "FAIL"} features {tuple(feats.shape)}')
    print('  The three-seed ensemble shares one backbone, so it adds two head passes,')
    print(f'  about {2 * lat_head["median_ms"]:.2f} ms.')
    return rows


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    machine = part0()
    x = torch.from_numpy(np.random.default_rng(SEED).standard_normal(CUT).astype('float32')).unsqueeze(0)
    rows = part1(x) + part2(x)

    print('\n\nPART 3. SUMMARY')
    print('===============')
    tab = pd.DataFrame(rows)
    tab['audio_s'] = CUT / SR
    tab['real_time_factor'] = tab['median_ms'] / 1000 / tab['audio_s']
    for k, v in machine.items():
        tab[k] = v
    show = tab[['detector', 'component', 'params_M', 'weights_file_MB', 'median_ms', 'p90_ms', 'real_time_factor']]
    print(show.round(3).to_string(index=False))
    print(f'\n  peak process memory: {peak_rss_mb():.0f} MB (both models loaded in turn)')
    print('  real_time_factor < 1 means faster than real time on this CPU.')
    tab.to_csv(OUT_CSV, index=False)
    print(f'\n  saved: {OUT_CSV}')
    print('\n\nDONE. Paste the output back.')
    return tab


if __name__ == '__main__':
    latency_table = main()
