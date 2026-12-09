#!/usr/bin/env python3
"""Post-hoc, branch/stage Grad-CAM for the frozen E04 seed-42 model.
Uses the E11 predictions for reproducible case selection; never trains or tunes.
Run alongside evaluate_xbd_e11.py, with the original preprocessing available.
"""
from __future__ import annotations
import argparse, csv, json, sys, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
from evaluate_xbd_e11 import make_model, CLASS_NAMES, sha256, read_csv, read_json


def select_cases(rows):
    """One deterministic high-confidence correct case per class and one missed
    damage case per damaged class, prioritizing different scene IDs where possible.
    These deliberately selected examples are not representative of frequencies.
    """
    cases, used, scenes = [], set(), set()
    def choose(name, matches):
        candidates = [r for r in rows if matches(r) and (r['scene_id'], r['building_index']) not in used]
        if not candidates:
            print(f'No matching example: {name}', flush=True)
            return
        r = min(candidates, key=lambda r: (r['scene_id'] in scenes, -max(float(r[f'p{i}']) for i in range(4)), r['scene_id'], int(r['building_index'])))
        cases.append((name,r)); used.add((r['scene_id'],r['building_index'])); scenes.add(r['scene_id'])
    for k in range(4):
        choose(f'correct_{k}', lambda r,k=k: int(r['true_label'])==k and int(r['predicted_label'])==k)
    for k in (1,2,3):
        choose(f'missed_{k}_as_0', lambda r,k=k: int(r['true_label'])==k and int(r['predicted_label'])==0)
    return cases


def branch_cams(model, images, target):
    """Each shared stage emits [pre,post] in one call for a single pair.
    Positive Grad-CAM is computed separately, with joint normalization per stage.
    Target is the saved predicted class logit, not a probability or the true label.
    """
    acts, hooks = {}, []
    for stage in ('layer1','layer2','layer3','layer4'):
        def capture(_module, _inputs, output, stage=stage):
            acts[stage] = output
        hooks.append(getattr(model.encoder, stage).register_forward_hook(capture))
    try:
        with torch.enable_grad():
            x = images.detach().requires_grad_(True)
            logits = model(x)
            assert logits.shape == (1,4) and torch.isfinite(logits).all()
            stages = ('layer1','layer2','layer3','layer4')
            gradients = torch.autograd.grad(logits[0,target], tuple(acts[s] for s in stages))
            maps, maxima = {}, {}
            for s,g in zip(stages,gradients):
                a = acts[s]
                assert a.shape[0] == 2 and a.shape == g.shape
                cam = (g.mean(dim=(2,3),keepdim=True)*a).sum(dim=1,keepdim=True).relu()
                cam = F.interpolate(cam,size=(224,224),mode='bilinear',align_corners=False).detach().cpu().numpy()[:,0]
                assert np.isfinite(cam).all()
                maximum = float(cam.max()); maxima[s] = maximum
                maps[s] = cam/maximum if maximum>0 else np.zeros_like(cam)
            prob = logits.detach().float().softmax(1)[0].cpu().numpy()
        return maps, maxima, prob
    finally:
        for hook in hooks: hook.remove()


def render(path, crops, cams, title):
    fig, ax = plt.subplots(2,5,figsize=(13,6),layout='constrained')
    cmap = plt.get_cmap('magma')
    for b in (0,1):
        for j,stage in enumerate(('original','layer1','layer2','layer3','layer4')):
            a=ax[b,j]; a.imshow(crops[b]); a.set_xticks([]); a.set_yticks([])
            if j:
                cam=cams[stage][b]
                a.imshow(cam,cmap=cmap,vmin=0,vmax=1,alpha=0.65*cam)
            if b==0: a.set_title(stage,fontsize=11)
            if j==0: a.set_ylabel(('Pre-disaster','Post-disaster')[b],fontsize=11)
    fig.suptitle(title,fontsize=11)
    fig.savefig(path,dpi=150,bbox_inches='tight'); plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--code',type=Path,required=True)
    ap.add_argument('--xbd',type=Path,required=True)
    ap.add_argument('--e11',type=Path,required=True)
    args=ap.parse_args()
    e11=args.e11.resolve(); code=args.code.resolve(); xbd=args.xbd.resolve()
    sys.path.insert(0,str(code))
    import xbd_dataset as prep
    gate=read_json(e11/'validation_gate.json'); assert gate['passed']
    name='E04_Seed_42'; architecture='multiscale_siamese_resnet18'
    entry=next(r for r in read_json(e11/'checkpoint_summary.json') if r['model']=='e04' and r['seed']==42)
    weight=e11/'models'/name/'best_model.pt'; assert sha256(weight)==entry['weights_sha256']
    best=torch.load(weight,map_location='cpu',weights_only=True)
    assert best['architecture']==architecture and best['epoch']==entry['best_epoch']
    assert tuple(best['class_names'])==CLASS_NAMES
    assert best['crop_config']==dict(image_size=224,context_scale=1.5,min_base=32)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model=make_model(architecture,pretrained=False)
    model.load_state_dict(best['model_state_dict'],strict=True)
    model.to(device).eval().requires_grad_(False)
    out=e11/'gradcam'; out.mkdir(exist_ok=True)
    records=[]
    for part in ('validation','heldout','test'):
        idx=code/'building_indices/cross_val.csv' if part=='validation' else e11/f'{part}_index.csv'
        if part=='validation': assert sha256(idx)==entry['signature']['val_index_sha256']
        else: assert sha256(idx)==read_json(idx.with_suffix('.summary.json'))['index_sha256']
        index=read_csv(idx); lookup={(r['scene_id'],r['building_index']):r for r in index}
        preds=read_csv(e11/f'{part}_{name}_predictions.csv')
        assert len(lookup)==len(index)==len(preds)
        assert {(r['scene_id'],r['building_index']) for r in preds}==set(lookup)
        for r in preds:
            assert int(r['true_label'])==int(lookup[(r['scene_id'],r['building_index'])]['label_id'])
        folder=xbd/('test' if part=='test' else 'tier1')/'images'
        for case,r in select_cases(preds):
            key=(r['scene_id'],r['building_index']); row=lookup[key]
            true,pred=int(r['true_label']),int(r['predicted_label'])
            box=prep.compute_crop_box(row,context_scale=1.5,min_base=32)
            raw=[prep._read_rgb(str(folder/f'{key[0]}_{t}_disaster.png')) for t in ('pre','post')]
            assert raw[0].size==raw[1].size==(1024,1024)
            crops=[prep.crop_with_padding(im,box,224) for im in raw]
            x=torch.cat([prep.to_tensor(im,True) for im in crops],dim=0).unsqueeze(0).to(device)
            cams,maxima,prob=branch_cams(model,x,pred)
            actual_pred=int(prob.argmax()); saved_prob=float(r[f'p{pred}'])
            fn=f'{part}_{case}_{key[0]}_{key[1]}'
            title=(f'{part} | {key[0]} | building {key[1]}\n'
                   f'True: {CLASS_NAMES[true]} | E11 prediction / CAM target: {CLASS_NAMES[pred]} ({saved_prob:.1%})\n'
                   f'FP32 prediction: {CLASS_NAMES[actual_pred]} | FP32 target probability: {prob[pred]:.1%}')
            render(out/f'{fn}.png',crops,cams,title)
            np.savez_compressed(out/f'{fn}_maps.npz',**cams)
            records.append(dict(partition=part,case=case,scene_id=key[0],building_index=int(key[1]),true_label=true,e11_predicted_label=pred,e11_confidence=saved_prob,fp32_prediction=actual_pred,fp32_target_probability=float(prob[pred]),prediction_matches=actual_pred==pred,crop_box=list(box),raw_cam_stage_max=maxima,image=f'{fn}.png',maps=f'{fn}_maps.npz'))
            print(f'{part} | {case} | {key[0]} #{key[1]} | saved {saved_prob:.1%} | FP32 match: {actual_pred==pred}',flush=True)
    (out/'gradcam_cases.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    (out/'method.json').write_text(json.dumps(dict(model=name,weights_sha256=entry['weights_sha256'],target='E11 predicted class logit',precision='float32',stages=['layer1','layer2','layer3','layer4'],normalization='joint pre/post maximum per stage per case; no cross-stage/case magnitude comparison',selection='highest saved confidence within each correct class and damaged-as-undamaged category, preferring unused scenes',limitations='Purposefully selected qualitative examples; Grad-CAM is not a causal explanation or damage localization mask. Zero maps remain zero. FP32 can differ from saved mixed precision predictions.'),indent=2)+'\n')
    print(f'GRAD-CAM COMPLETE: {len(records)} examples; {sum(r["prediction_matches"] for r in records)} FP32 prediction matches.',flush=True)

if __name__=='__main__': main()
