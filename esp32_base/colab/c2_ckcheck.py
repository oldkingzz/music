import sys, os
os.chdir('/content/duet/seed-vc'); sys.path.insert(0, '/content/duet/seed-vc')
import torch, glob, yaml
p = glob.glob('checkpoints/**/DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth', recursive=True)[0]
sd = torch.load(p, map_location='cpu')
net = sd['net'] if 'net' in sd else sd
for k in ['estimator.conv1.weight', 'estimator.conv2.weight', 'estimator.res_projection.weight', 'estimator.input_pos', 'estimator.t_embedder2.mlp.0.weight']:
    print(k, tuple(net['cfm'][k].shape) if k in net['cfm'] else 'ABSENT')
from modules.commons import build_model, recursive_munch
cfg = yaml.safe_load(open(glob.glob('checkpoints/**/config_dit_mel_seed_uvit_whisper_base_f0_44k.yml', recursive=True)[0]))
mp = recursive_munch(cfg['model_params']); mp.dit_type = 'DiT'
m = build_model(mp, stage='DiT')
msd = m['cfm'].state_dict()
for k in ['estimator.conv1.weight', 'estimator.conv2.weight', 'estimator.res_projection.weight', 'estimator.input_pos', 'estimator.t_embedder2.mlp.0.weight']:
    print('model', k, tuple(msd[k].shape) if k in msd else 'ABSENT')
print(cfg['model_params']['DiT'])
