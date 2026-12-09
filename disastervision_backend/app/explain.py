"""Positive Grad-CAM, matching the archived E11 branch/stage method."""
import base64
import io
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .preprocessing import compute_crop_box, crop_with_padding, to_tensor

STAGES = ('layer1','layer2','layer3','layer4')

def png64(image):
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')

def overlay(crop, cam):
    # Display-only heat palette; use the same joint normalization as E11.
    ramp = np.array([[0,0,0],[140,20,100],[240,75,25],[255,240,120]], dtype=np.float32)
    t = np.linspace(0,1,len(ramp))
    heat = np.stack([np.interp(cam,t,ramp[:,i]) for i in range(3)],axis=-1)
    alpha = 0.65*cam[...,None]
    out = np.asarray(crop,dtype=np.float32)*(1-alpha)+heat*alpha
    return Image.fromarray(np.clip(out,0,255).astype(np.uint8))

def explain_building(model, device, pre, post, box, target=None):
    crop_box = compute_crop_box(box,context_scale=1.5,min_base=32)
    crops = [crop_with_padding(im,crop_box,224) for im in (pre,post)]
    acts, hooks = {}, []
    try:
        for stage in STAGES:
            def capture(_module,_inputs,output,stage=stage):
                acts[stage] = output
            hooks.append(getattr(model.encoder,stage).register_forward_hook(capture))
        with torch.enable_grad():
            x = torch.cat([to_tensor(im,True) for im in crops]).unsqueeze(0).to(device).requires_grad_(True)
            logits = model(x)
            if logits.shape != (1,4) or not torch.isfinite(logits).all():
                raise RuntimeError('Invalid model output')
            scores = logits.detach().float().softmax(1)[0].cpu().tolist()
            predicted = int(logits.detach().argmax(1).item())
            target = predicted if target is None else target
            gradients = torch.autograd.grad(logits[0,target],tuple(acts[s] for s in STAGES))
            stages = []
            for s,g in zip(STAGES,gradients):
                a = acts[s]
                if a.shape != g.shape or a.shape[0] != 2:
                    raise RuntimeError('Unexpected shared encoder activation shape')
                cam = (g.mean(dim=(2,3),keepdim=True)*a).sum(dim=1,keepdim=True).relu()
                cam = F.interpolate(cam,size=(224,224),mode='bilinear',align_corners=False).detach().cpu().numpy()[:,0]
                if not np.isfinite(cam).all():
                    raise RuntimeError('Non-finite activation map')
                maximum = float(cam.max())
                cam = cam/maximum if maximum>0 else np.zeros_like(cam)
                stages.append({'stage':s,'raw_max':maximum,'pre_png':png64(overlay(crops[0],cam[0])),'post_png':png64(overlay(crops[1],cam[1]))})
        return {'crop_box':list(crop_box),'predicted_class_id':predicted,'target_class_id':target,'target_score':scores[target],'scores':scores,'original':{'pre_png':png64(crops[0]),'post_png':png64(crops[1])},'stages':stages}
    finally:
        for hook in hooks:
            hook.remove()
