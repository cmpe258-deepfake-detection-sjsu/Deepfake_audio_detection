# Live demo: run the real XLS-R detector (Zahira's three heads) on the demo clips and print verdicts.
# Screen-record this cell's output for the video. CPU works (about 1 minute including model load).
import os, glob, numpy as np, soundfile as sf, torch
from torch import nn
from transformers import AutoFeatureExtractor, AutoModel
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
D = '/content/drive/MyDrive'
THRESHOLD = 1.1714                      # fixed on ASVspoof 5 dev
CLIPS = {'Real voice, original':        'E_0006411258',
         'Same recording after C07':     'E_0000802421',
         'AI voice (A17)':               'E_0009258320',
         'AI voice + filter (A18)':      'E_0005287691'}

class LayerWeightedHead(nn.Module):
    def __init__(self, num_layers, feature_dim):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.classifier = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, 256),
                                        nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 2))
    def forward(self, x):
        w = torch.softmax(self.layer_weights, dim=0)
        return self.classifier((x * w[None, :, None]).sum(dim=1))

def find(fid):
    hits = glob.glob(f'/content/trimmed_eval/**/*{fid}*', recursive=True) or \
           glob.glob(f'{D}/demo_clips/**/*{fid}*', recursive=True)
    return hits[0]

def prepare(path, crop=64600):
    w, sr = sf.read(path, dtype='float32')
    w = w.mean(1) if w.ndim > 1 else w
    if w.size < crop:
        w = np.tile(w, crop // w.size + 1)
    return w[:crop]

print('Loading XLS-R 300M and the three trained heads ...')
ext = AutoFeatureExtractor.from_pretrained('facebook/wav2vec2-xls-r-300m')
xlsr = AutoModel.from_pretrained('facebook/wav2vec2-xls-r-300m', output_hidden_states=True).eval()
heads = []
for s in (258, 259, 260):
    ck = torch.load(f'{D}/XLS-R/models/xlsr_seed_{s}.pt', map_location='cpu', weights_only=True)
    h = LayerWeightedHead(ck['num_layers'], ck['feature_dim']); h.load_state_dict(ck['state_dict']); heads.append(h.eval())

print(f'\nXLS-R deepfake detector   (score >= {THRESHOLD} means REAL)\n' + '-' * 62)
with torch.inference_mode():
    for label, fid in CLIPS.items():
        x = ext([prepare(find(fid))], sampling_rate=16000, return_tensors='pt')['input_values']
        hs = xlsr(x, output_hidden_states=True).hidden_states
        f = torch.stack([torch.cat((h.mean(1), h.std(1, unbiased=False)), -1) for h in hs], dim=1)
        lg = torch.stack([h(f) for h in heads]).mean(0)[0]
        score = float(lg[1] - lg[0])
        print(f'{label:28s} {fid}   score {score:+7.2f}   ->  {"REAL" if score >= THRESHOLD else "FAKE"}')
