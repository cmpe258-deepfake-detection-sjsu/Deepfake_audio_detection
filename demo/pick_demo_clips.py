"""Find new demo clips that do exactly what the video says, then play them so you can pick nicer voices.
Shot A: a real recording that XLS-R calls REAL, and its own C07 copy that XLS-R calls FAKE.
Shot B: an A17 fake both detectors call FAKE, and an A18 fake (same speaker if possible) that AASIST calls
REAL and XLS-R calls FAKE. Scores are on the same trimmed audio you will hear."""
import glob, os, re, subprocess
import numpy as np, pandas as pd, soundfile as sf
from IPython.display import Audio, Markdown, display
from google.colab import drive
if not os.path.ismount('/content/drive'):
    drive.mount('/content/drive')
D = '/content/drive/MyDrive'
THR = {'AASIST': 7.527943, 'XLS-R': 1.1714}
cols = ['SPEAKER_ID', 'FLAC_FILE_NAME', 'SPEAKER_GENDER', 'CODEC', 'CODEC_Q', 'CODEC_SEED',
        'ATTACK_TAG', 'ATTACK_LABEL', 'KEY', 'TMP']
proto = pd.read_csv(f'{D}/shriya_aasist/keys/ASVspoof5.eval.track_1.tsv', sep=r'\s+', header=None,
                    names=cols, dtype=str).set_index('FLAC_FILE_NAME')

# trimmed audio (Shriya's tars) -> local disk
TRIM = '/content/trimmed_eval'
os.makedirs(TRIM, exist_ok=True)
for t in sorted(glob.glob(f'{D}/shriya_aasist/vad/trimmed_audio/*.tar')):
    if not os.path.exists(f'{TRIM}/.done_{os.path.basename(t)}'):
        print(f'unpacking {os.path.basename(t)} ...', flush=True)
        subprocess.run(['tar', '-xf', t, '-C', TRIM], check=True)
        open(f'{TRIM}/.done_{os.path.basename(t)}', 'w').close()
idre = re.compile(r'E_\d{10}')
audio = {}
for dp, _, fs in os.walk(TRIM):
    for f in fs:
        m = idre.search(f)
        if m and f.endswith(('.flac', '.wav')):
            audio[m.group(0)] = os.path.join(dp, f)
print(f'trimmed clips available: {len(audio):,}')

# scores on the trimmed audio
def load(path):
    s = pd.read_csv(path, sep='\t', dtype={'filename': str})
    s['filename'] = s.filename.str.extract(r'(E_\d{10})')[0]
    return s.set_index('filename')['cm-score']
xl = load(f'{D}/XLS-R/ssl_detector/scores/xlsr_eval_vad_trimmed.tsv')
cand = [p for p in glob.glob(f'{D}/shriya_aasist/**/*.tsv', recursive=True)
        if 'aasist' in os.path.basename(p).lower() and ('trim' in p.lower() or 'vad' in p.lower())]
print('AASIST trimmed-score files found:', [os.path.relpath(c, D) for c in cand])
aa = load(cand[0]) if cand else None
df = proto.loc[proto.index.intersection(list(audio))].copy()
df['XLS-R'] = xl.reindex(df.index)
df['AASIST'] = aa.reindex(df.index) if aa is not None else np.nan
df['dur'] = [sf.info(audio[f]).duration for f in df.index]
real = lambda d, s: s >= THR[d]

def play(f, label):
    r = df.loc[f]
    v = lambda d: '—' if pd.isna(r[d]) else f'{r[d]:+.2f} {"REAL" if real(d, r[d]) else "FAKE"}'
    print(f'  {label}: {f}  speaker {r.SPEAKER_ID} ({r.SPEAKER_GENDER})  {r.dur:.1f} s   XLS-R {v("XLS-R")}   AASIST {v("AASIST")}')
    x, sr = sf.read(audio[f], dtype='float32')
    display(Audio(x, rate=sr))

# Shot A: same recording, uncoded REAL -> C07 FAKE (XLS-R)
c07 = df[(df.CODEC == 'C07') & (df.KEY == 'bonafide')]
pairs = []
for f, r in c07.iterrows():
    src = r.CODEC_SEED
    if src in df.index and real('XLS-R', df.loc[src, 'XLS-R']) and not real('XLS-R', r['XLS-R']) \
            and 3 <= df.loc[src, 'dur'] <= 7:
        pairs.append((src, f, df.loc[src, 'XLS-R'] - r['XLS-R']))
pairs = sorted(pairs, key=lambda t: -t[2])
display(Markdown(f'### Shot A: {len(pairs)} pairs qualify (showing 6, a mix of voices)'))
shown, gend = 0, {}
for src, f, _ in pairs:
    g = df.loc[src, 'SPEAKER_GENDER']
    if gend.get(g, 0) >= 3:
        continue
    gend[g] = gend.get(g, 0) + 1
    display(Markdown(f'**A{shown + 1}**'))
    play(src, 'original')
    play(f, 'C07 copy')
    shown += 1
    if shown == 6:
        break

# Shot B: A17 caught by both; A18 passes AASIST, caught by XLS-R
unc = df[df.CODEC == '-']
a17 = unc[(unc.ATTACK_LABEL == 'A17') & ~unc['XLS-R'].apply(lambda s: real('XLS-R', s))]
a18 = unc[(unc.ATTACK_LABEL == 'A18') & ~unc['XLS-R'].apply(lambda s: real('XLS-R', s))]
if aa is not None:
    a17 = a17[~a17.AASIST.apply(lambda s: real('AASIST', s))]
    a18 = a18[a18.AASIST.apply(lambda s: real('AASIST', s))]
a17, a18 = a17[a17.dur.between(3, 7)], a18[a18.dur.between(3, 7)]
same = sorted(set(a17.SPEAKER_ID) & set(a18.SPEAKER_ID))
display(Markdown(f'### Shot B: {len(a17)} A17 and {len(a18)} A18 clips qualify; '
                 f'{len(same)} speakers have both (showing up to 4)'))
for i, spk in enumerate((same or list(a18.SPEAKER_ID.unique()))[:4]):
    display(Markdown(f'**B{i + 1}** (speaker {spk})'))
    if spk in set(a17.SPEAKER_ID):
        play(a17[a17.SPEAKER_ID == spk].index[0], 'A17 plain fake')
    play(a18[a18.SPEAKER_ID == spk].index[0], 'A18 filtered fake')
if aa is None:
    print('\nNOTE: no AASIST scores on trimmed audio found, so Shot B is filtered on XLS-R only. '
          'Check AASIST for the clips you pick before using them.')
