"""Local research inference API. No training, no automatic building detection."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
import hashlib
import io
import json
import os
import threading

import torch
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError, model_validator

from .model import MultiScaleSiameseResNet18
from .preprocessing import compute_crop_box, crop_with_padding, to_tensor

BASE = Path(__file__).resolve().parents[1]
CARD = json.loads((BASE / 'model/model_card.json').read_text(encoding='utf-8'))
CLASSES = CARD['class_names']
MAX_UPLOAD = 12 * 1024 * 1024
MAX_BOXES = 128
BATCH_SIZE = 8

class BuildingBox(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=80)
    x0: float = Field(ge=0, le=1024)
    y0: float = Field(ge=0, le=1024)
    x1: float = Field(ge=0, le=1024)
    y1: float = Field(ge=0, le=1024)

    @model_validator(mode='after')
    def check_dimensions(self):
        if self.x1 - self.x0 < 3 or self.y1 - self.y0 < 3:
            raise ValueError('Each bounding box must be at least 3 x 3 pixels, with x1 > x0 and y1 > y0.')
        return self

BOX_LIST = TypeAdapter(Annotated[list[BuildingBox], Field(min_length=1, max_length=MAX_BOXES)])

def load_model(weights: Path, device: torch.device):
    if not weights.is_file():
        raise RuntimeError('Model weights missing. Run scripts/import_checkpoint.py first.')
    digest = hashlib.sha256()
    with weights.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    if digest.hexdigest() != CARD['weights_sha256']:
        raise RuntimeError('Checkpoint SHA-256 mismatch. Import the original E11 archive.')
    checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
    if (checkpoint['architecture'] != CARD['architecture'] or
        list(checkpoint['class_names']) != CLASSES or
        checkpoint['epoch'] != CARD['epoch'] or
        checkpoint['crop_config'] != CARD['crop_config']):
        raise RuntimeError('Unexpected checkpoint configuration.')
    model = MultiScaleSiameseResNet18(pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    if sum(p.numel() for p in model.parameters()) != CARD['parameters']:
        raise RuntimeError('Unexpected model parameter count.')
    return model.requires_grad_(False).eval().to(device)

@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device(os.getenv('DV_DEVICE', 'cpu'))
    if device.type not in {'cpu','cuda'} or (device.type == 'cuda' and not torch.cuda.is_available()):
        raise RuntimeError('Set DV_DEVICE=cpu, or use CUDA with a compatible PyTorch installation.')
    if device.type == 'cpu':
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    app.state.model = load_model(Path(os.getenv('DV_WEIGHTS', str(BASE/'model/best_model.pt'))), device)
    app.state.device = device
    app.state.lock = threading.Lock()
    yield
    del app.state.model

app = FastAPI(title='DisasterVision AI', version='0.2.0', lifespan=lifespan,
              description='Frozen E04 building-level damage classification. Research prototype; supply aligned 1024×1024 imagery and building bounding boxes. Human verification required.')

@app.get('/health')
def health(request: Request):
    return {'status':'ok', 'model_loaded':True, 'device':str(request.app.state.device), 'checkpoint':CARD['checkpoint']}

@app.get('/model')
def model_info():
    return {**CARD,'inference_precision':'float32','requires_aligned_images':True,'scene_size':[1024,1024],'max_buildings_per_request':MAX_BOXES,'scores_calibrated':False}

def decode_scene(upload: UploadFile):
    data = upload.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, 'Each image is limited to 12 MiB.')
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in {'PNG','JPEG'} or getattr(image,'n_frames',1) != 1:
                raise HTTPException(422,'Only single-frame PNG or JPEG images are supported.')
            if image.size != (1024,1024):
                raise HTTPException(422,'Images must be aligned 1024 x 1024 pixel tiles. No automatic resizing or registration is performed.')
            rgb = image.convert('RGB')
            rgb.load()
            return rgb
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(422,'Invalid or unreadable image.') from None

@app.post('/predict')
def predict(request: Request,
            pre_image: Annotated[UploadFile, File(description='Aligned pre-disaster PNG/JPEG tile')],
            post_image: Annotated[UploadFile, File(description='Aligned post-disaster PNG/JPEG tile')],
            boxes: Annotated[str, Form(description='JSON array of {id,x0,y0,x1,y1} pixel boxes')]):
    if len(boxes) > 65536:
        raise HTTPException(413,'Bounding box JSON is too large.')
    try:
        buildings = BOX_LIST.validate_json(boxes)
    except ValidationError as exc:
        raise HTTPException(422,detail=exc.errors(include_url=False,include_context=False,include_input=False)) from None
    if len({b.id for b in buildings}) != len(buildings):
        raise HTTPException(422,'Building IDs must be unique.')
    pre, post = decode_scene(pre_image), decode_scene(post_image)
    model, device = request.app.state.model, request.app.state.device
    predictions = []
    with request.app.state.lock, torch.inference_mode():
        for start in range(0,len(buildings),BATCH_SIZE):
            batch = buildings[start:start+BATCH_SIZE]
            coords = [compute_crop_box(b.model_dump(), context_scale=1.5,min_base=32) for b in batch]
            tensors = [torch.cat([to_tensor(crop_with_padding(im,box,224),True) for im in (pre,post)],dim=0) for box in coords]
            logits = model(torch.stack(tensors).to(device)).float()
            if not torch.isfinite(logits).all():
                raise HTTPException(500,'Non-finite model output.')
            for b, crop, scores in zip(batch,coords,logits.softmax(1).cpu().tolist()):
                predicted = max(range(4),key=scores.__getitem__)
                predictions.append({'id':b.id,'bbox':b.model_dump(exclude={'id'}),'crop_box':list(crop),'class_id':predicted,'damage_label':CLASSES[predicted],'confidence':scores[predicted],'probabilities':dict(zip(CLASSES,scores))})
    counts = {c:sum(p['damage_label']==c for p in predictions) for c in CLASSES}
    return {'checkpoint':CARD['checkpoint'],'image_size':[1024,1024],'buildings':len(predictions),'counts':counts,'predictions':predictions,'warning':CARD['warning'],'scores_calibrated':False}

@app.post('/explain')
def explain(request: Request,
            pre_image: Annotated[UploadFile, File()],
            post_image: Annotated[UploadFile, File()],
            box: Annotated[str, Form(description='One JSON object {id,x0,y0,x1,y1}')],
            target_class: Annotated[int | None, Form(ge=0,le=3)] = None):
    from .explain import explain_building
    if len(box)>4096:
        raise HTTPException(413,'Bounding box JSON is too large.')
    try:
        building = BuildingBox.model_validate_json(box)
    except ValidationError as exc:
        raise HTTPException(422,detail=exc.errors(include_url=False,include_context=False,include_input=False)) from None
    pre,post=decode_scene(pre_image),decode_scene(post_image)
    with request.app.state.lock:
        data=explain_building(request.app.state.model,request.app.state.device,pre,post,building.model_dump(),target_class)
    return {'id':building.id,'checkpoint':CARD['checkpoint'],**data,'target_label':CLASSES[data['target_class_id']], 'predicted_label':CLASSES[data['predicted_class_id']], 'normalization':'Joint pre/post maximum per stage; no cross-stage or cross-case magnitude comparison.', 'warning':'Positive attribution to the target class logit, not a causal explanation or pixel-level damage mask. '+CARD['warning'],'scores_calibrated':False}
