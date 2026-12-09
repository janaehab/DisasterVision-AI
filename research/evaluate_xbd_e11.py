#!/usr/bin/env python3
"""E11 frozen-model building classification. No training or train cache construction.
Run validate before evaluate. All six models share each inference batch.
Uses original xbd_dataset.py preprocessing, and E03/E04 model definitions from E10.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, random, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import ResNet18_Weights, resnet18
from shapely import wkt
from tqdm import tqdm
CLASS_NAMES = ("no-damage", "minor-damage", "major-damage", "destroyed")


class SiameseResNet18(nn.Module):
    """Shared encoder; fuse post-event appearance and absolute temporal difference."""
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        features = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()
        self.fc = nn.Linear(2 * features, 4)

    def forward(self, images):
        if images.ndim != 4 or images.shape[1] != 6:
            raise ValueError("Expected concatenated pre/post RGB crops: [B, 6, H, W]")
        pre, post = images[:, :3], images[:, 3:]
        # One shared encoder call: joint batch-normalization statistics for both views.
        features = self.encoder(torch.cat((pre, post), dim=0))
        pre_f, post_f = features.chunk(2, dim=0)
        return self.fc(torch.cat((post_f, (post_f - pre_f).abs()), dim=1))

class MultiScaleSiameseResNet18(nn.Module):
    """Retain E03's deep features and add shallow, spatially aware differences."""
    stage_channels = (64, 128, 256, 512)

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.encoder.fc = nn.Identity()
        self.fc = nn.Linear(2 * sum(self.stage_channels), 4)

    def fused_features(self, images):
        if images.ndim != 4 or images.shape[1] != 6:
            raise ValueError("Expected concatenated pre/post RGB crops: [B, 6, H, W]")
        pre, post = images[:, :3], images[:, 3:]
        # Same joint batch-normalization statistics as E03.
        e = self.encoder
        x = torch.cat((pre, post), dim=0)
        x = e.maxpool(e.relu(e.bn1(e.conv1(x))))
        shallow = []
        for stage in (e.layer1, e.layer2, e.layer3):
            x = stage(x)
            pre_map, post_map = x.chunk(2, dim=0)
            # Calculate absolute differences BEFORE pooling, so spatially
            # opposite changes cannot cancel in the global feature average.
            post_vec = e.avgpool(post_map).flatten(1)
            change_vec = e.avgpool((post_map - pre_map).abs()).flatten(1)
            shallow.extend((post_vec, change_vec))
        # Keep the exact E03 deep feature calculation, including pooling first.
        x = e.layer4(x)
        pre_vec, post_vec = e.avgpool(x).flatten(1).chunk(2, dim=0)
        deep = (post_vec, (post_vec - pre_vec).abs())
        return torch.cat((*deep, *shallow), dim=1)

    def forward(self, images):
        return self.fc(self.fused_features(images))

def make_model(architecture: str = "multiscale_siamese_resnet18", pretrained: bool = True) -> nn.Module:
    if architecture == "siamese_resnet18":
        return SiameseResNet18(pretrained=pretrained)
    if architecture == "multiscale_siamese_resnet18":
        return MultiScaleSiameseResNet18(pretrained=pretrained)
    raise ValueError(f"Unsupported E10 architecture: {architecture}")

def confusion_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Always return all four classes, even if some are absent from a small batch."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.ndim != 1 or y_pred.shape != y_true.shape:
        raise ValueError("Predictions and labels must be matching 1D arrays")
    if not len(y_true):
        raise ValueError("Cannot evaluate empty labels")
    if np.any((y_true < 0) | (y_true > 3) | (y_pred < 0) | (y_pred > 3)):
        raise ValueError("Label outside 0..3")
    confusion = np.bincount(4 * y_true + y_pred, minlength=16).reshape(4, 4)
    tp = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros(4), where=predicted > 0)
    recall = np.divide(tp, support, out=np.zeros(4), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(4), where=(precision + recall) > 0)
    return {
        "samples": int(len(y_true)),
        "accuracy": float(tp.sum() / len(y_true)),
        "macro_f1": float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "confusion_matrix_true_rows_pred_columns": confusion.tolist(),
        "per_class": {
            name: {
                "support": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
    }

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Controls obvious nondeterminism, but exact bitwise reproducibility
    # still varies by hardware and library versions.
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# Locked before held-out inference: tolerances in absolute metric units.
F1_TOL = 0.001  # 0.10 percentage points
ACC_TOL = 0.001
RECALL_TOL = 0.005
RUNS = {(m, s) for m in ('e03', 'e04') for s in (42, 123, 2026)}
ARCH = {'e03': 'siamese_resnet18', 'e04': 'multiscale_siamese_resnet18'}

def sha256(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''):
            h.update(b)
    return h.hexdigest()

def read_csv(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

def read_json(p):
    return json.loads(p.read_text(encoding='utf-8'))

def write_json(p, obj):
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, p)

def write_csv(p, rows, fields):
    tmp = p.with_suffix(p.suffix + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    os.replace(tmp, p)

def event(scene):
    return scene.rsplit('_', 1)[0]

def inventory(folder):
    sets = [{p.name[:-len(suffix)] for p in (folder / directory).glob('*'+suffix)}
            for directory, suffix in [('images','_pre_disaster.png'), ('images','_post_disaster.png'),
                                      ('labels','_pre_disaster.json'), ('labels','_post_disaster.json')]]
    assert all(s == sets[0] for s in sets), f'Incomplete scene inventory: {folder}'
    return sets[0]

def check_audit(code, xbd, out):
    report = read_json(code/'splits/split_report.json')
    audit = read_json(out/'scene_audit.json')
    tr, va = (read_csv(code/'splits'/f'cross_{p}.csv') for p in ('train','val'))
    t, v = ({r['scene_id'] for r in rows} for rows in (tr, va))
    assert len(t)==len(tr)==1963 and len(v)==len(va)==493 and not t&v
    assert all(event(r['scene_id']) == r['disaster_event'] and r['split']=='train' for r in tr+va)
    assert t==set(audit['train_scenes']) and v==set(audit['val_scenes'])
    tier1, test = inventory(xbd/'tier1'), inventory(xbd/'test')
    assert len(tier1)==2799 and len(test)==933 and t|v <= tier1
    held = tier1 - (t|v)
    he = report['cross_event_heldout']
    assert he==audit['heldout_event']=='hurricane-michael'
    assert len(held)==343 and {event(s) for s in held}=={he}
    assert all(event(s)!=he for s in t|v)
    assert not (tier1 & test)
    assert held==set(audit['heldout_candidates']) and test==set(audit['test_candidates'])
    assert {event(s) for s in test}==set(report['standard']['final_test']['events'])
    return {'validation': v, 'heldout': held, 'test': test}

def build_index(scenes, folder, partition, builder, dest):
    # Reproduce the original training index filters and 5-decimal bbox serialization.
    rows, skipped, counts = [], Counter(), Counter()
    for scene in tqdm(sorted(scenes), desc=f'Index {partition}'):
        doc = read_json(folder/'labels'/f'{scene}_post_disaster.json')
        features = doc.get('features',{}).get('xy')
        if not isinstance(features,list): raise ValueError(f'Invalid features.xy: {scene}')
        for i, f in enumerate(features):
            if not isinstance(f,dict): skipped['malformed_feature']+=1; continue
            props=f.get('properties') or {}
            if not isinstance(props,dict) or str(props.get('feature_type','building')).lower()!='building':
                skipped['not_building']+=1; continue
            label=builder.normalize_label(props.get('subtype'))
            if label not in builder.LABEL_TO_ID: skipped['unclassified_or_unknown']+=1; continue
            try:
                g=wkt.loads(f.get('wkt') or '')
                if g.is_empty or not g.is_valid or g.geom_type not in ('Polygon','MultiPolygon'):
                    skipped['invalid_geometry']+=1; continue
                x0,y0,x1,y1=g.bounds
                if not all(math.isfinite(a) for a in (x0,y0,x1,y1,g.area)) or g.area<=0:
                    skipped['invalid_geometry']+=1; continue
                if min(x1-x0,y1-y0)<3.0: skipped['too_small']+=1; continue
                if x1<=0 or y1<=0 or x0>=1024 or y0>=1024:
                    skipped['outside_image']+=1; continue
            except Exception:
                skipped['invalid_geometry']+=1; continue
            rows.append(dict(protocol='cross', partition=partition, source_split='train' if partition=='heldout' else 'test',
                scene_id=scene, disaster_event=event(scene), building_index=i, damage_label=label,
                label_id=builder.LABEL_TO_ID[label], x0=f'{x0:.5f}', y0=f'{y0:.5f}', x1=f'{x1:.5f}', y1=f'{y1:.5f}',
                polygon_area_px2=f'{g.area:.5f}', bbox_touches_edge=int(x0<0 or y0<0 or x1>1024 or y1>1024)))
            counts[label]+=1
    assert rows and set(counts)==set(CLASS_NAMES), f'{partition}: missing labels/classes; inspect mirror'
    assert len({(r['scene_id'],r['building_index']) for r in rows})==len(rows)
    write_csv(dest,rows,builder.FIELDS)
    report=dict(partition=partition, complete_scenes=len(scenes), scenes_with_indexed_buildings=len({r['scene_id'] for r in rows}),
                buildings=len(rows), label_counts=dict(counts), skipped_features=dict(skipped), index_sha256=sha256(dest))
    write_json(dest.with_suffix('.summary.json'),report)
    print(json.dumps(report,indent=2),flush=True)
    return read_csv(dest)

class EvalDataset(Dataset):
    def __init__(self, rows, folder, preprocessing):
        self.rows=rows; self.folder=folder; self.p=preprocessing
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]; scene=r['scene_id']
        box=self.p.compute_crop_box(r,context_scale=1.5,min_base=32)
        pre,post=[self.p._read_rgb(str(self.folder/'images'/f'{scene}_{t}_disaster.png')) for t in ('pre','post')]
        if pre.size!=post.size or pre.size!=(1024,1024): raise ValueError(f'Unexpected dimensions: {scene}')
        images=[self.p.to_tensor(self.p.crop_with_padding(im,box,224),True) for im in (pre,post)]
        return {'image':torch.cat(images,dim=0),'label':int(r['label_id']), 'row':i}

def load_models(out, code, device):
    summary=read_json(out/'checkpoint_summary.json')
    assert len(summary)==6 and {(r['model'],r['seed']) for r in summary}==RUNS
    models={}; references={}; hashes={}
    for r in summary:
        name=f"{r['model'].upper()}_Seed_{r['seed']}"
        folder=out/'models'/name
        weight=folder/'best_model.pt'
        assert sha256(weight)==r['weights_sha256'], name
        sig=r['signature']
        for key,val in [('architecture',ARCH[r['model']]),('seed',r['seed']),('protocol','cross'),('batch_size',64),('image_size',224),('context_scale',1.5),('min_base',32)]:
            assert sig[key]==val,(name,key)
        for p in ('train','val'):
            assert sig[f'{p}_index_sha256']==sha256(code/'building_indices'/f'cross_{p}.csv')
        best=torch.load(weight,map_location='cpu',weights_only=True)
        assert best['architecture']==ARCH[r['model']] and best['epoch']==r['best_epoch']
        assert tuple(best['class_names'])==CLASS_NAMES
        assert best['crop_config']==dict(image_size=224,context_scale=1.5,min_base=32)
        m=make_model(best['architecture'],pretrained=False)
        m.load_state_dict(best['model_state_dict'],strict=True)
        assert sum(p.numel() for p in m.parameters())==({'e03':11180612,'e04':11184196}[r['model']])
        m.requires_grad_(False); models[name]=m.to(device).eval()
        references[name]=read_json(folder/'best_validation.json')
        assert math.isclose(references[name]['macro_f1'],r['macro_f1'],abs_tol=1e-8)
        hashes[name]=sha256(weight)
    return models,references,hashes

def infer(rows,folder,preprocessing,models,device,out,partition,workers):
    assert all(r['damage_label']==CLASS_NAMES[int(r['label_id'])] for r in rows)
    ds=EvalDataset(rows,folder,preprocessing)
    loader=DataLoader(ds,batch_size=64,shuffle=False,num_workers=workers,pin_memory=True)
    pred={name:[] for name in models}; probabilities={name:[] for name in models}
    total_loss=Counter(); truth=[]; order=[]
    since=time.perf_counter()
    with torch.no_grad():
        for b in tqdm(loader,desc=f'{partition}: all six models'):
            x=b['image'].to(device,non_blocking=True); y=b['label'].to(device,non_blocking=True)
            truth.extend(b['label'].tolist()); order.extend(b['row'].tolist())
            for name,m in models.items():
                with torch.autocast(device_type='cuda',enabled=True):
                    logits=m(x); loss=nn.functional.cross_entropy(logits,y)
                assert torch.isfinite(logits).all() and torch.isfinite(loss)
                total_loss[name]+=float(loss)*len(y)
                pred[name].append(logits.argmax(1).cpu().numpy())
                probabilities[name].append(logits.float().softmax(1).cpu().numpy())
    assert order==list(range(len(rows)))
    truth=np.asarray(truth,dtype=np.int64)
    assert np.array_equal(truth,[int(r['label_id']) for r in rows])
    elapsed=time.perf_counter()-since
    result={}
    for name in models:
        p=np.concatenate(pred[name]); prob=np.concatenate(probabilities[name]); distances=np.abs(truth-p)
        metrics=confusion_metrics(truth,p)
        metrics.update(ordinal_mae=float(distances.mean()),severe_error_rate=float((distances>=2).mean()),
                       severe_errors=int((distances>=2).sum()),loss=total_loss[name]/len(rows))
        result[name]=metrics
        records=[]
        for i,r in enumerate(rows):
            records.append(dict(scene_id=r['scene_id'],building_index=r['building_index'],disaster_event=r['disaster_event'],
                true_label=int(truth[i]),predicted_label=int(p[i]),**{f'p{k}':float(prob[i,k]) for k in range(4)}))
        write_csv(out/f'{partition}_{name}_predictions.csv',records,list(records[0]))
        print(f"{partition} | {name} | macro-F1={metrics['macro_f1']*100:.4f}% | acc={metrics['accuracy']*100:.4f}%",flush=True)
    write_json(out/f'{partition}_metrics.json',dict(partition=partition,models=result,total_wall_seconds=elapsed,
              note='Wall time covers data loading and all six models, not isolated per-model throughput.'))
    return result

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['validate','evaluate'])
    ap.add_argument('--code',type=Path,required=True)
    ap.add_argument('--xbd',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=Path('/kaggle/working/E11'))
    ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args(); code=a.code.resolve(); xbd=a.xbd.resolve(); out=a.out.resolve()
    assert torch.cuda.is_available(),'GPU required for validation parity with training AMP'
    assert a.workers>=0
    sys.path.insert(0,str(code))
    import build_xbd_building_index as builder
    import xbd_dataset as preprocessing
    assert Path(builder.__file__).resolve()==code/'build_xbd_building_index.py'
    assert Path(preprocessing.__file__).resolve()==code/'xbd_dataset.py'
    assert builder.LABEL_TO_ID=={v:i for i,v in enumerate(CLASS_NAMES)}
    scenes=check_audit(code,xbd,out)
    set_seed(42); device=torch.device('cuda')
    models,refs,hashes=load_models(out,code,device)
    fingerprint=dict(weights=hashes,script=sha256(Path(__file__)),audit=sha256(out/'scene_audit.json'),
        val_index=sha256(code/'building_indices/cross_val.csv'),preprocessing=sha256(code/'xbd_dataset.py'),
        builder=sha256(code/'build_xbd_building_index.py'),torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0))
    gate=out/'validation_gate.json'
    if a.stage=='validate':
        if gate.exists(): gate.unlink()  # no stale success marker after a new failed validation
        rows=read_csv(code/'building_indices/cross_val.csv')
        assert len(rows)==25181 and {r['scene_id'] for r in rows}<=scenes['validation']
        assert all(r['protocol']=='cross' and r['partition']=='val' and r['source_split']=='train' for r in rows)
        assert [sum(int(r['label_id'])==i for r in rows) for i in range(4)]==[19285,2135,2086,1675]
        got=infer(rows,xbd/'tier1',preprocessing,models,device,out,'validation',a.workers)
        checks={}
        for n,m in got.items():
            ref=refs[n]
            f=abs(m['macro_f1']-ref['macro_f1']); acc=abs(m['accuracy']-ref['accuracy'])
            rec=max(abs(m['per_class'][k]['recall']-ref['per_class'][k]['recall']) for k in CLASS_NAMES)
            exact=m['confusion_matrix_true_rows_pred_columns']==ref['confusion_matrix_true_rows_pred_columns']
            checks[n]=dict(macro_f1_abs_diff=f,accuracy_abs_diff=acc,max_recall_abs_diff=rec,exact_confusion=exact,
                           passed=(f<=F1_TOL and acc<=ACC_TOL and rec<=RECALL_TOL))
        passed=all(v['passed'] for v in checks.values())
        write_json(gate,dict(passed=passed,fingerprint=fingerprint,checks=checks,
                  tolerances=dict(macro_f1=F1_TOL,accuracy=ACC_TOL,max_class_recall=RECALL_TOL)))
        print(json.dumps(checks,indent=2)); assert passed,'Validation mismatch: investigate before held-out evaluation'
        print('ALL SIX VALIDATION REPRODUCTION CHECKS PASSED!',flush=True)
    else:
        g=read_json(gate)
        assert g['passed'] and g['fingerprint']==fingerprint,'Missing/stale validation gate: rerun validate'
        for partition,source in [('heldout','tier1'),('test','test')]:
            dest=out/f'{partition}_index.csv'
            rows=build_index(scenes[partition],xbd/source,partition,builder,dest)
            infer(rows,xbd/source,preprocessing,models,device,out,partition,a.workers)
        print('E11 COMPLETE: all six frozen models evaluated on both partitions.',flush=True)

if __name__=='__main__': main()
