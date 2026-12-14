#!/usr/bin/env python3
'controlled_residual head-orientation forecasting experiment.\nQuaternion-only controlled-residual adaptation; NOT an exact reproduction.\nInput: scalar-first quaternions at 100 Hz; output: next 20 samples (200 ms).\nRun --self-test, then --smoke, before full training. See README.md for paper deviations.'

SOURCE = 'Yoon et al., ICCE 2022, doi:10.1109/ICCE53296.2022.9730327'

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import random
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np
import h5py
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

FS, HORIZON, MAX_CONTEXT = 100, 20, 400
VERSION = 'abc-paper-adaptations-v1'


def qnorm(q):
    return q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).clamp_min(1e-8)


def qconj(q):
    return q * q.new_tensor([1., -1., -1., -1.])


def qmul(a, b):
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                        aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw), -1)


def qlog(q):
    """Shortest rotation vector, radians. Stable zero-angle derivative."""
    q = qnorm(q)
    q = torch.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    n = torch.sqrt((v*v).sum(-1, keepdim=True).clamp_min(1e-16))
    return v * (2 * torch.atan2(n, q[..., :1].clamp_min(0)) / n)


def qexp(r):
    a2 = (r*r).sum(-1, keepdim=True)
    a = torch.sqrt(a2.clamp_min(1e-16))
    scale = torch.where(a2 < 1e-8, .5-a2/48+a2*a2/3840, torch.sin(a/2)/a)
    return qnorm(torch.cat((torch.cos(a/2), scale*r), -1))


def angle_rad(a, b):
    d = qmul(qconj(qnorm(a)), qnorm(b))
    return 2 * torch.atan2(torch.linalg.vector_norm(d[..., 1:], dim=-1), d[..., 0].abs())


def canonical(q):
    """Resolve q/-q identically; exact pi rotations have an unavoidable tie."""
    q = qnorm(q)
    return torch.where(q[..., :1] < 0, -q, q)


def relative_history(q):
    # Invariant to a common left/world rotation. No future samples used.
    return canonical(qmul(qconj(q[:, -1:]), qnorm(q)))


def motion_features(q):
    """Pose and increments in the fixed coordinate frame of the last observation."""
    r = relative_history(q)
    v = qlog(qmul(r[:, 1:], qconj(r[:, :-1]))) * FS
    v = torch.cat((torch.zeros_like(v[:, :1]), v), 1)
    return qlog(r), v


def integrate_world_increments(q0, omega):
    # omega is in the fixed frame of q0; left-compose relative rotations.
    r = torch.zeros_like(q0)
    r[:, 0] = 1
    out = []
    for i in range(HORIZON):
        r = qnorm(qmul(qexp(omega[:, i]/FS), r))
        out.append(qmul(q0, r))
    return qnorm(torch.stack(out, 1))


def stable_split(user):
    h = int(hashlib.sha256(user.encode()).hexdigest()[:8], 16) / 16**8
    return 'val' if h < .1 else 'test' if h < .2 else 'train'


def stable_int(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:16], 16)


def json_write(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def decode(v):
    return v.decode() if isinstance(v, bytes) else str(v)


def corpus_index(root, cache):
    """Scan metadata only; fail on unreadable HDF5 rather than silently omit users."""
    root, cache = Path(root).resolve(), Path(cache)
    files = sorted(set(root.rglob('*.h5')) | set(root.rglob('*.hdf5')))
    if not files:
        raise ValueError(f'No HDF5 files under {root}. Extract users.zip first, or point --data to its extracted folder.')
    inventory = [(str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns) for p in files]
    signature = hashlib.sha256(json.dumps(inventory).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache/'index.json'
    if path.exists():
        data = json.loads(path.read_text())
        if data.get('signature') == signature and data.get('version') == VERSION:
            print(f'Reusing index: {len(data["segments"]):,} segments', flush=True)
            return data
    records, unknown_rate = [], 0
    for i, p in enumerate(files):
        with h5py.File(p, 'r') as f:
            hz = f.attrs.get('sample_rate_hz')
            if hz is not None and abs(float(hz)-FS) > 1e-3:
                raise ValueError(f'{p}: sample rate {hz}, expected {FS}')
            unknown_rate += int(hz is None)
            order = f.attrs.get('quaternion_order')
            if order is not None:
                order = decode(order) if isinstance(order, (bytes, str)) else ','.join(map(decode, order))
                if order.replace(' ', '').replace('[', '').replace(']', '').replace('"', '').replace("'", '') not in ('w,x,y,z', 'wxyz'):
                    raise ValueError(f'{p}: unsupported quaternion order {order}')
            def visit(name, obj):
                if not isinstance(obj, h5py.Dataset) or name.split('/')[-1] != 'quaternions':
                    return
                if obj.ndim != 2 or obj.shape[1] != 4:
                    raise ValueError(f'{p}:{name} has shape {obj.shape}, expected [N,4]')
                g = obj.parent
                user = g.attrs.get('user_id')
                if user is None:
                    parts = name.split('/')
                    if len(parts) >= 4 and parts[0] == 'segments':
                        user = parts[1]
                    else:
                        raise ValueError(f'{p}:{name}: missing user_id; refusing an ambiguous split')
                session = decode(g.attrs.get('session_id', g.name))
                records.append({'file': str(p.relative_to(root)), 'key': name,
                                'n': int(obj.shape[0]), 'user': decode(user), 'session': session,
                                'split': stable_split(decode(user))})
            f.visititems(visit)
        if (i+1) % 5000 == 0:
            print(f'Indexed {i+1:,}/{len(files):,} files', flush=True)
    data = {'version': VERSION, 'signature': signature, 'files': len(files),
            'files_without_sample_rate_metadata': unknown_rate, 'segments': records}
    json_write(path, data)
    if unknown_rate:
        print(f'{unknown_rate} files lack sample-rate metadata; assuming preprocessed 100 Hz data.')
    return data


class H5Windows(Dataset):
    """Lazy windows, worker-local file handles; does not load the corpus into RAM."""
    def __init__(self, root, records, length, count=0, seed=0, windows=None):
        self.root, self.records, self.length = Path(root), records, length
        self.count, self.seed, self.windows = count, seed, windows
        self.handles = OrderedDict()
        groups = defaultdict(lambda: defaultdict(list))
        for i, r in enumerate(records):
            if r['n'] >= length:
                groups[r['user']][r['session']].append(i)
        self.users = sorted(groups)
        self.groups = [[groups[u][s] for s in sorted(groups[u])] for u in self.users]
        if not self.users:
            raise ValueError('No eligible users/windows in this split.')

    def __len__(self):
        return len(self.windows) if self.windows is not None else self.count

    def __getstate__(self):
        d = self.__dict__.copy()
        d['handles'] = OrderedDict()
        return d

    def close(self):
        for f in self.handles.values():
            f.close()
        self.handles.clear()

    def __getitem__(self, i):
        if self.windows is None:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(i)]))
            # Equal users, then equal sessions, then equal segments, then uniform starts.
            sessions = self.groups[int(rng.integers(len(self.groups)))]
            segs = sessions[int(rng.integers(len(sessions)))]
            j = segs[int(rng.integers(len(segs)))]
            start = int(rng.integers(self.records[j]['n']-self.length+1))
        else:
            j, start = self.windows[i]
        r = self.records[j]
        filename = r['file']
        if filename not in self.handles:
            self.handles[filename] = h5py.File(self.root/filename, 'r')
            if len(self.handles) > 16:
                self.handles.popitem(last=False)[1].close()
        f = self.handles[filename]
        self.handles.move_to_end(filename)
        q = np.asarray(f[r['key']][start:start+self.length], dtype=np.float32)
        norm = np.linalg.norm(q, axis=-1, keepdims=True)
        if q.shape != (self.length, 4) or not np.isfinite(q).all() or (norm < 1e-6).any():
            raise ValueError(f'Invalid quaternion window: {filename}:{r["key"]}@{start}')
        return torch.from_numpy(q/norm), r['user']


def eval_windows(records, per_user, seed):
    # Independent of model, context, train seed, and worker scheduling.
    groups = defaultdict(list)
    for j, r in enumerate(records):
        if r['n'] >= MAX_CONTEXT+HORIZON:
            groups[r['user']].append(j)
    windows = []
    for user in sorted(groups):
        rng = np.random.default_rng(stable_int(f'{seed}:{user}'))
        ids = groups[user]
        capacities = np.array([records[j]['n']-MAX_CONTEXT-HORIZON+1 for j in ids], dtype=np.int64)
        ends = np.cumsum(capacities)
        n = min(per_user, int(ends[-1]))
        # Uniform among every eligible stride-1 start for this user, no duplicate windows.
        for rank in rng.choice(int(ends[-1]), n, replace=False):
            slot = int(np.searchsorted(ends, rank, side='right'))
            start = int(rank-(ends[slot-1] if slot else 0))
            windows.append((ids[slot], start))
    if not windows:
        raise ValueError('No 420-sample evaluation windows; check corpus/split.')
    return windows


class LegacyEval(Dataset):
    """Read the supplied baseline script's exact val.bin/test.bin windows, if available."""
    def __init__(self, directory, split):
        directory = Path(directory)
        self.meta = json.loads((directory/'meta.json').read_text())
        self.n = self.meta[f'n_{split}']
        self.users = [self.meta['users'][i] for i in self.meta[f'owner_{split}']]
        if len(self.users) != self.n or any(stable_split(u) != split for u in self.users):
            raise ValueError('Baseline cache user split/owner metadata mismatch.')
        self.path = directory/f'{split}.bin'
        if self.path.stat().st_size != self.n*420*4*4:
            raise ValueError('Baseline cache byte size is not float32 [N,420,4].')
        self.array = None

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        if self.array is None:
            self.array = np.memmap(self.path, mode='r', dtype='float32', shape=(self.n,420,4))
        q = np.array(self.array[i], copy=True)
        norm = np.linalg.norm(q, axis=-1, keepdims=True)
        if not np.isfinite(q).all() or (norm < 1e-6).any():
            raise ValueError(f'Invalid baseline cache window {i}')
        return torch.from_numpy(q/norm), self.users[i]


def loader(dataset, args, training=False):
    return DataLoader(dataset, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                      pin_memory=args.device == 'cuda', drop_last=training,
                      multiprocessing_context='spawn' if args.workers else None)


def loss_fn(pred, target, extra, args):
    e = angle_rad(pred, target)
    geo = e[:, -1].mean() + args.aux * e.mean()
    if 'logvar' in extra:
        residual = qlog(qmul(qconj(pred), target))
        # Diagonal local tangent-space Gaussian, radians^2, not calibrated coverage on SO(3).
        s = extra['logvar']
        nll = .5 * (residual.square()*torch.exp(-s)+s).mean()
        if args.loss == 'nll':
            return nll
        return geo + args.nll_weight*nll
    return geo


def bootstrap_user_mean(errors, users, seed=2026, draws=1000):
    # User-cluster bootstrap preserving the window-weighted mean.
    _, inverse = np.unique(users, return_inverse=True)
    sums = np.bincount(inverse, weights=errors)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(draws):
        ix = rng.integers(len(counts), size=len(counts))
        values.append(sums[ix].sum()/counts[ix].sum())
    return np.percentile(values, [2.5,97.5]).tolist()


@torch.no_grad()
def evaluate(net, dl, device, save_prefix=None):
    net.eval()
    errors, speeds, users, stds = [], [], [], []
    baseline = {'last': [], 'cv': [], 'damped_cv_beta_0.9': []}
    for q, u in dl:
        pred, extra = net(q[:, :MAX_CONTEXT].to(device))
        # Metrics on CPU float64 also support Apple MPS (which lacks float64).
        x, y = q[:, :MAX_CONTEXT], q[:, MAX_CONTEXT:]
        pred = pred.cpu()
        # Double precision evaluation avoids the float32 acos resolution floor.
        errors.append(torch.rad2deg(angle_rad(pred.double(), y.double())).cpu().numpy())
        speed = torch.rad2deg(angle_rad(x[:, -2].double(), x[:, -1].double()))*FS
        speeds.append(speed.cpu().numpy()); users.extend(u)
        if 'logvar' in extra:
            stds.append(extra['logvar'].detach().cpu().exp().sqrt().numpy())
        w = qlog(qmul(qconj(x[:, -2]), x[:, -1]))*FS
        for name, beta in [('cv',1.),('damped_cv_beta_0.9',.9)]:
            increments = w[:,None]*q.new_tensor([beta**(i+1) for i in range(HORIZON)])[None,:,None]
            p = integrate_world_increments(x[:,-1], increments)
            baseline[name].append(torch.rad2deg(angle_rad(p.double(), y.double())).cpu().numpy())
        baseline['last'].append(torch.rad2deg(angle_rad(x[:,-1:, :].double(), y.double())).cpu().numpy())
    e, speed, users = np.concatenate(errors), np.concatenate(speeds), np.asarray(users)
    summary = {'windows':len(e), 'users':len(np.unique(users)),
               'endpoint_mean_deg':float(e[:,-1].mean()), 'all_horizons_mean_deg':float(e.mean()),
               'endpoint_p95_deg':float(np.percentile(e[:,-1],95)),
               'endpoint_user_cluster_ci95_deg':bootstrap_user_mean(e[:,-1],users),
               'per_horizon_mean_deg':e.mean(0).tolist(), 'regimes':{}, 'baselines':{}}
    for name, low, high in [('still',0,5),('slow',5,50),('moving',50,150),('fast',150,float('inf'))]:
        ix = (speed>=low)&(speed<high)
        summary['regimes'][name]={'windows':int(ix.sum()), 'endpoint_mean_deg':float(e[ix,-1].mean()) if ix.any() else None}
    for name, parts in baseline.items():
        b = np.concatenate(parts)
        summary['baselines'][name]={'endpoint_mean_deg':float(b[:,-1].mean()),
                                    'per_horizon_mean_deg':b.mean(0).tolist(),
                                    'model_minus_baseline_ci95_deg':bootstrap_user_mean(e[:,-1]-b[:,-1],users)}
    if save_prefix is not None:
        arrays = {'errors_deg':e,'speed_deg_s':speed,'users':users}
        if stds:
            arrays['predicted_axis_std_rad'] = np.concatenate(stds)
        np.savez_compressed(str(save_prefix)+'.npz', **arrays)
        json_write(str(save_prefix)+'.json', summary)
    return summary


class ExportModel(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, context):
        return self.net(context)[0]


def export_model(net, out, example):
    import onnx
    import onnxruntime as ort
    model = ExportModel(copy.deepcopy(net).cpu().eval())
    example = example[:1].cpu()
    path = out/'model.onnx'
    torch.onnx.export(model, (example,), str(path), input_names=['context'], output_names=['prediction'],
                      opset_version=17, dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(7)
    inputs = [example.numpy()]
    for _ in range(4):
        increments = torch.tensor(rng.normal(0,.015,(1,MAX_CONTEXT,3)),dtype=torch.float32)
        inputs.append(qexp(increments.cumsum(1)).numpy())
    max_diff, max_angle = 0., 0.
    with torch.no_grad():
        for x in inputs:
            a = model(torch.from_numpy(x)).numpy()
            b = session.run(None, {'context':x})[0]
            max_diff = max(max_diff,float(np.abs(a-b).max()))
            max_angle = max(max_angle,float(torch.rad2deg(angle_rad(torch.from_numpy(a).double(),torch.from_numpy(b).double())).max()))
            if not np.isfinite(b).all() or max_diff > 2e-4:
                raise RuntimeError(f'ONNX parity failed: max abs {max_diff}')
    x = inputs[0]
    for _ in range(20): session.run(None, {'context':x})
    times=[]
    for _ in range(100):
        start=time.perf_counter(); session.run(None, {'context':x}); times.append((time.perf_counter()-start)*1000)
    result={'max_abs_difference':max_diff,'max_angle_difference_deg':max_angle,
            'cpu_onnx_median_ms':float(np.median(times)),'cpu_onnx_p95_ms':float(np.percentile(times,95)),
            'protocol':'batch 1, float32, full stateless [1,400,4] call, 1 CPU thread, 20 warmups, 100 calls',
            'onnx_bytes':path.stat().st_size}
    json_write(out/'export_validation.json',result)
    (out/'run_inference.py').write_text('''import numpy as np
import onnxruntime as ort
from pathlib import Path

def load_model(model_dir):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(str(Path(model_dir)/"model.onnx"), sess_options=options, providers=["CPUExecutionProvider"])

def predict(model, context):
    q = np.asarray(context, dtype=np.float32)
    if q.shape != (400,4) or not np.isfinite(q).all():
        raise ValueError("Expected finite [400,4] scalar-first quaternions")
    n = np.linalg.norm(q,axis=-1,keepdims=True)
    if (n < 1e-6).any():
        raise ValueError("Zero-norm input quaternion")
    return model.run(None,{"context":(q/n)[None]})[0][0]
''')
    print('ONNX:', result, flush=True)


def self_test(model_factory, args):
    torch.manual_seed(123)
    torch.set_num_threads(1)
    z = torch.zeros(2,3,requires_grad=True)
    qexp(z).sum().backward()
    assert torch.isfinite(z.grad).all()
    r = torch.randn(2,MAX_CONTEXT,3)*.02
    q = qexp(r.cumsum(1))
    net = model_factory(args).eval()
    p, extra = net(q)
    assert p.shape == (2,HORIZON,4) and torch.isfinite(p).all()
    assert torch.allclose(p.norm(dim=-1),torch.ones(2,HORIZON),atol=2e-5)
    signs = torch.where(torch.rand(2,MAX_CONTEXT,1)>.5,1.,-1.)
    p2,_=net(q*signs)
    assert angle_rad(p,p2).max()<1e-4, 'Quaternion sign invariance failed'
    world = qexp(torch.tensor([[.3,-.2,.1],[.1,.2,.3]]))[:,None]
    p3,_=net(qmul(world,q))
    assert angle_rad(qmul(world,p),p3).max()<2e-4, 'World-rotation equivariance failed'
    identity = torch.zeros(2,MAX_CONTEXT,4); identity[...,0]=1
    pi, ei = net(identity)
    assert torch.isfinite(pi).all()
    loss=loss_fn(p,q[:,-1:].expand(-1,HORIZON,-1),extra,args)
    loss.backward()
    assert all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
    net.zero_grad()
    pp, ee = net(identity)
    loss_fn(pp,identity[:,-1:].expand(-1,HORIZON,-1),ee,args).backward()
    assert all(torch.isfinite(v.grad).all() for v in net.parameters() if v.grad is not None)
    # Constant-axis analytic integration check.
    w=torch.tensor([[[0.,0.,1.]]]).expand(1,HORIZON,3)
    start=torch.tensor([[1.,0.,0.,0.]])
    expected=qexp(torch.tensor([[[0.,0.,(j+1)/FS] for j in range(HORIZON)]]))
    assert angle_rad(integrate_world_increments(start,w),expected).max()<1e-6
    print('PASS: shapes, unit norms, sign invariance, coordinate equivariance, finite gradients, quaternion integration.')


def synthetic_corpus(root):
    """Small deterministic fixture for --smoke, not evidence of forecasting accuracy."""
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    selected=defaultdict(list)
    for i in range(1000):
        u=f'synthetic-{i:04d}'
        if len(selected[stable_split(u)])<3: selected[stable_split(u)].append(u)
        if all(len(selected[s])==3 for s in ('train','val','test')): break
    for split, uu in selected.items():
        for k,u in enumerate(uu):
            t=np.arange(800)/FS
            angle=.4*np.sin((k+1)*t)+.2*t
            q=np.stack((np.cos(angle/2),np.zeros_like(t),np.zeros_like(t),np.sin(angle/2)),-1)
            with h5py.File(root/f'{u}.h5','w') as f:
                f.attrs['sample_rate_hz']=FS; f.attrs['quaternion_order']='w,x,y,z'
                g=f.create_group(f'segments/{u}/session/000')
                g.attrs['user_id']=u; g.attrs['session_id']='session'
                g.create_dataset('quaternions',data=q.astype('float32'))
    return root


def main(model_factory, model_name):
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data',type=Path,help='Extracted corpus folder containing .h5/.hdf5 shards')
    ap.add_argument('--cache',type=Path,default=Path('abc_cache'))
    ap.add_argument('--out',type=Path,default=Path('runs')/model_name)
    ap.add_argument('--baseline-cache',type=Path,help='Optional directory containing original meta.json, val.bin, test.bin')
    ap.add_argument('--context',type=int,default=100)
    ap.add_argument('--hidden',type=int,default=128)
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--steps-per-epoch',type=int,default=500)
    ap.add_argument('--batch',type=int,default=128)
    ap.add_argument('--workers',type=int,default=2)
    ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--weight-decay',type=float,default=1e-4)
    ap.add_argument('--aux',type=float,default=.25)
    ap.add_argument('--seed',type=int,default=0)
    ap.add_argument('--eval-seed',type=int,default=1337)
    ap.add_argument('--eval-windows-per-user',type=int,default=40)
    ap.add_argument('--device',choices=['auto','cpu','cuda','mps'],default='auto')
    ap.add_argument('--test',action='store_true',help='Explicitly evaluate TEST after selecting best checkpoint on validation')
    ap.add_argument('--export',action='store_true',help='Export fixed-shape batch-1 ONNX and check parity')
    ap.add_argument('--resume',type=Path,help='Resume a last.pt checkpoint at its next epoch (same configuration)')
    ap.add_argument('--eval-only',type=Path,help='Evaluate a trusted best.pt checkpoint without training')
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--smoke',action='store_true',help='Synthetic end-to-end run if --data omitted; 2 training steps otherwise')
    ap.add_argument('--teacher-forcing-start',type=float,default=.5)
    ap.add_argument('--loss',choices=['hybrid','nll'],default='hybrid',help='MOUNT only: geodesic+NLL or NLL')
    ap.add_argument('--nll-weight',type=float,default=.01)
    ap.add_argument('--gate',choices=['adaptive','fixed','off'],default='adaptive',help='Controlled-residual ablation')
    args=ap.parse_args()
    if args.device=='auto':
        args.device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if not 24<=args.context<=MAX_CONTEXT: ap.error('--context must be 24..400')
    if model_name=='controlled_residual' and (args.context-HORIZON)%4: ap.error('Controlled residual needs (context-20) divisible by 4')
    if min(args.hidden,args.epochs,args.steps_per_epoch,args.batch,args.eval_windows_per_user)<1 or args.workers<0:
        ap.error('Sizes must be positive and workers nonnegative')
    if not 0<=args.teacher_forcing_start<=1: ap.error('Teacher forcing must be in [0,1]')
    if args.loss=='nll' and model_name!='mount': ap.error('--loss nll is only supported by MOUNT')
    if args.resume and args.eval_only: ap.error('Choose --resume or --eval-only')
    if args.self_test:
        self_test(model_factory,args); return
    args.out.mkdir(parents=True,exist_ok=True)
    if args.smoke:
        args.epochs,args.steps_per_epoch,args.batch,args.workers,args.eval_windows_per_user=1,2,4,0,2
        if args.data is None: args.data=synthetic_corpus(args.out/'synthetic_corpus')
    if args.data is None: ap.error('--data is required (or use --smoke without data)')
    if not (args.resume or args.eval_only) and (args.out/'last.pt').exists():
        ap.error('Output already has a checkpoint; use --resume or choose another --out')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(args.seed)
    index=corpus_index(args.data,args.cache)
    records=index['segments']
    split_records={s:[r for r in records if r['split']==s] for s in ('train','val','test')}
    provenance={'version':VERSION,'model':model_name,'source':SOURCE,'corpus_signature':index['signature'],
                'split':'sha256(user_id) first 8 hex digits / 16**8: val<.1, test<.2, else train',
                'sample_rate_hz':FS,'horizon_samples':HORIZON,'horizon_ms':200,
                'args':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                'torch_version':torch.__version__,'numpy_version':np.__version__,
                'sampling':'train: uniform user, session, segment, start; refreshed every epoch; evaluation: capped uniform windows per user',
                'splits':{s:{'users':len({r['user'] for r in rs}), 'segments':len(rs), 'samples':sum(r['n'] for r in rs)} for s,rs in split_records.items()}}
    for s,rs in split_records.items():
        eligible=[r for r in rs if r['n'] >= (args.context+HORIZON if s=='train' else MAX_CONTEXT+HORIZON)]
        provenance['splits'][s]['eligible_users']=len({r['user'] for r in eligible})
        provenance['splits'][s]['eligible_segments']=len(eligible)
    print(json.dumps(provenance['splits'],indent=2),flush=True)
    def make_eval(split):
        if args.baseline_cache:
            ds=LegacyEval(args.baseline_cache,split)
            json_write(args.out/f'{split}_windows.json',{'baseline_cache':str(args.baseline_cache.resolve()),
                         'windows':len(ds),'ordering':'original cache order','meta_sha256':hashlib.sha256((args.baseline_cache/'meta.json').read_bytes()).hexdigest()})
        else:
            rows=split_records[split]
            windows=eval_windows(rows,args.eval_windows_per_user,args.eval_seed)
            json_write(args.out/f'{split}_windows.json',
                       [{'file':rows[j]['file'],'key':rows[j]['key'],'start':start,'user':rows[j]['user']} for j,start in windows])
            ds=H5Windows(args.data,rows,MAX_CONTEXT+HORIZON,windows=windows)
        return ds,loader(ds,args)
    val_ds,val_dl=make_eval('val')
    net=model_factory(args).to(args.device)
    provenance['parameters']=sum(p.numel() for p in net.parameters())
    print(f'{model_name}: {provenance["parameters"]:,} parameters; device={args.device}',flush=True)
    opt=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs*args.steps_per_epoch,eta_min=args.lr*.05)
    best,start_epoch=float('inf'),0
    checkpoint_path=args.resume or args.eval_only
    if checkpoint_path:
        ck=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
        if ck['provenance']['model']!=model_name or ck['provenance']['corpus_signature']!=index['signature']:
            raise ValueError('Checkpoint model/corpus mismatch')
        for name in ('context','hidden','gate'):
            if ck['provenance']['args'][name]!=getattr(args,name): raise ValueError(f'Checkpoint {name} mismatch; pass original value')
        net.load_state_dict(ck['model'])
        if args.resume:
            for name in ('epochs','steps_per_epoch','seed','batch','lr','aux','loss','nll_weight','teacher_forcing_start','weight_decay','eval_seed','eval_windows_per_user'):
                if ck['provenance']['args'][name]!=getattr(args,name): raise ValueError(f'Resume {name} mismatch')
            if args.resume.resolve().parent!=args.out.resolve(): raise ValueError('Resume in the original --out directory')
            opt.load_state_dict(ck['optimizer']); scheduler.load_state_dict(ck['scheduler'])
            start_epoch,best=ck['epoch']+1,ck['best']
            torch.set_rng_state(ck['rng'])
            if args.device=='cuda' and ck.get('cuda_rng'): torch.cuda.set_rng_state_all(ck['cuda_rng'])
    json_write(args.out/'config.json',provenance)
    history_path=args.out/'history.csv'
    if not args.eval_only:
        for epoch in range(start_epoch,args.epochs):
            train_ds=H5Windows(args.data,split_records['train'],args.context+HORIZON,
                               count=args.steps_per_epoch*args.batch,seed=args.seed+epoch*1000003)
            net.train(); running=0.; began=time.perf_counter()
            for step,(q,_) in enumerate(loader(train_ds,args,True)):
                q=q.to(args.device); x,y=q[:,:-HORIZON],q[:,-HORIZON:]
                progress=(epoch+step/args.steps_per_epoch)/max(1,args.epochs/2)
                tf=args.teacher_forcing_start*max(0.,1-progress) if model_name=='quaternet' else 0.
                opt.zero_grad(set_to_none=True)
                pred,extra=net(x,target=y,teacher_forcing=tf)
                loss=loss_fn(pred,y,extra,args)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step(); scheduler.step(); running+=loss.item()
                if (step+1)%50==0: print(f'epoch {epoch+1}/{args.epochs}, step {step+1}/{args.steps_per_epoch}, loss {running/(step+1):.5f}',flush=True)
            train_ds.close()
            result=evaluate(net,val_dl,args.device)
            score=result['endpoint_mean_deg']; improved=score<best; best=min(best,score)
            ck={'model':net.state_dict(),'optimizer':opt.state_dict(),'scheduler':scheduler.state_dict(),
                'epoch':epoch,'best':best,'rng':torch.get_rng_state(),
                'cuda_rng':torch.cuda.get_rng_state_all() if args.device=='cuda' else None,'provenance':provenance}
            torch.save(ck,args.out/'last.tmp'); (args.out/'last.tmp').replace(args.out/'last.pt')
            if improved:
                torch.save(ck,args.out/'best.tmp'); (args.out/'best.tmp').replace(args.out/'best.pt')
            exists=history_path.exists()
            with history_path.open('a',newline='') as f:
                w=csv.writer(f)
                if not exists: w.writerow(['epoch','train_loss','val_endpoint_deg','val_all_deg','seconds'])
                w.writerow([epoch+1,running/args.steps_per_epoch,score,result['all_horizons_mean_deg'],time.perf_counter()-began])
            print(f'Epoch {epoch+1}: validation {score:.4f} deg; best {best:.4f}',flush=True)
        ck=torch.load(args.out/'best.pt',map_location='cpu',weights_only=False)
        net.load_state_dict(ck['model'])
    result=evaluate(net,val_dl,args.device,args.out/'metrics_val')
    print('Final validation:',json.dumps(result),flush=True)
    if args.test:
        test_ds,test_dl=make_eval('test')
        result=evaluate(net,test_dl,args.device,args.out/'metrics_test')
        print('TEST:',json.dumps(result),flush=True)
        if hasattr(test_ds,'close'): test_ds.close()
    if args.export:
        example=next(iter(val_dl))[0][:,:MAX_CONTEXT]
        export_model(net,args.out,example)
    if hasattr(val_ds,'close'): val_ds.close()



class PaperModel(nn.Module):
    """Controlled residual motion learning, adapted from Yoon et al. ICCE 2022.

    Three stacked LSTMs encode four blocks. An observed historical forecast
    error controls residual angular velocity at each future horizon/axis.
    No raw IMU/translation: angular motion is derived from quaternions.
    Historical candidate is ungated (avoids a recursive gate); this is an
    explicit adaptation, not an exact author-code reproduction.
    """
    def __init__(self, args):
        super().__init__()
        self.context, self.window = args.context, args.context-HORIZON
        self.block = self.window//4
        self.gate_mode = args.gate
        self.rnn1 = nn.LSTM(self.block*6, args.hidden, batch_first=True)
        self.rnn2 = nn.LSTM(args.hidden, args.hidden, batch_first=True)
        self.rnn3 = nn.LSTM(args.hidden, 3, batch_first=True)
        self.act = nn.LeakyReLU(.5)
        self.residual = nn.Linear(4*3, HORIZON*3)
        self.gate = nn.Sequential(nn.Linear(HORIZON*3,64),nn.LeakyReLU(.5),
                                  nn.Linear(64,HORIZON*3),nn.Sigmoid())
        self.fixed_gate = nn.Parameter(torch.zeros(1,HORIZON,3))
        nn.init.zeros_(self.residual.weight); nn.init.zeros_(self.residual.bias)

    def candidate(self, q):
        pose, velocity = motion_features(q)
        f = torch.cat((pose/math.pi, velocity/10),-1)
        f = f.reshape(q.shape[0],4,self.block*6)
        z,_=self.rnn1(f); z,_=self.rnn2(self.act(z)); z,_=self.rnn3(self.act(z))
        residual = self.residual(self.act(z).reshape(q.shape[0],12)).reshape(-1,HORIZON,3)*10
        base = velocity[:,-1:, :].expand(-1,HORIZON,-1)
        return base, residual

    def forward(self, context, target=None, teacher_forcing=0.):
        q=qnorm(context[:,-self.context:])
        base,residual=self.candidate(q[:,-self.window:])
        if self.gate_mode=='adaptive':
            # Ends 20 samples before now. Everything compared here is observed history.
            old=q[:,:self.window]
            old_base,old_residual=self.candidate(old)
            future_observed=q[:,self.window-1:]
            fixed_frame=canonical(qmul(qconj(old[:,-1:]),future_observed))
            observed_velocity=qlog(qmul(fixed_frame[:,1:],qconj(fixed_frame[:,:-1])))*FS
            past_error=(old_base+old_residual-observed_velocity)/10
            alpha=self.gate(past_error.reshape(q.shape[0],-1)).reshape(-1,HORIZON,3)
        elif self.gate_mode=='fixed':
            alpha=torch.sigmoid(self.fixed_gate)
        else:
            alpha=torch.ones_like(residual)
        prediction=integrate_world_increments(q[:,-1],base+alpha*residual)
        return prediction, {}


if __name__ == '__main__':
    main(PaperModel, 'controlled_residual')
