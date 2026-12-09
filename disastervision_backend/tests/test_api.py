import io
import json
from pathlib import Path
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from app.main import app, CARD
from app.preprocessing import compute_crop_box, crop_with_padding, to_tensor

@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c:
        yield c

@pytest.fixture(scope='module')
def scenes():
    pre = Image.new('RGB',(1024,1024),(123,145,167))
    post = pre.copy()
    post.paste((35,45,55),(500,500,600,600))
    return pre,post

def png(image):
    f=io.BytesIO();image.save(f,format='PNG');return f.getvalue()

BOXES=[{'id':'edge','x0':0,'y0':0,'x1':10,'y1':12}, {'id':'interior','x0':500,'y0':500,'x1':600,'y1':600}]

def predict(client,scenes,boxes):
    return client.post('/predict',files={'pre_image':('pre.png',png(scenes[0]),'image/png'),'post_image':('post.png',png(scenes[1]),'image/png')},data={'boxes':json.dumps(boxes)})

def test_health(client):
    r=client.get('/health'); assert r.status_code==200
    assert r.json()['model_loaded'] and r.json()['checkpoint']=='E04_Seed_42'
    assert sum(p.numel() for p in app.state.model.parameters())==11184196
    assert not app.state.model.training
    assert all(not p.requires_grad for p in app.state.model.parameters())

def test_model_info(client):
    r=client.get('/model');assert r.status_code==200
    data=r.json();assert data['scores_calibrated'] is False
    assert data['evaluation']['heldout']['macro_f1']<0.32

def test_real_weights_prediction(client,scenes):
    r=predict(client,scenes,BOXES);assert r.status_code==200,r.text
    body=r.json();assert body['buildings']==2
    assert sum(body['counts'].values())==2 and body['scores_calibrated'] is False
    assert [p['id'] for p in body['predictions']]==['edge','interior']
    tensors=[]
    for b,p in zip(BOXES,body['predictions']):
        box=compute_crop_box(b,context_scale=1.5,min_base=32)
        assert p['crop_box']==list(box)
        tensors.append(torch.cat([to_tensor(crop_with_padding(im,box,224)) for im in scenes]))
        assert sum(p['probabilities'].values())==pytest.approx(1,abs=1e-6)
        assert p['confidence']==max(p['probabilities'].values())
    with torch.inference_mode():
        expected=app.state.model(torch.stack(tensors).to(app.state.device)).float().softmax(1).cpu()
    for row,p in zip(expected,body['predictions']):
        assert p['class_id']==int(row.argmax())
        assert list(p['probabilities'].values())==pytest.approx(row.tolist(),abs=1e-6)

@pytest.mark.parametrize('boxes',[[],[dict(BOXES[0],x1=1)],[dict(BOXES[0],x0=-1)],[dict(BOXES[0],x1=1025)],[BOXES[0],BOXES[0]],[dict(BOXES[0],x1=float('nan'))]])
def test_invalid_boxes(client,scenes,boxes):
    assert predict(client,scenes,boxes).status_code==422

def test_wrong_size(client,scenes):
    assert predict(client,(Image.new('RGB',(224,224)),scenes[1]),BOXES).status_code==422

def test_bad_image(client,scenes):
    r=client.post('/predict',files={'pre_image':('pre.png',b'bad','image/png'),'post_image':('post.png',png(scenes[1]),'image/png')},data={'boxes':json.dumps(BOXES)})
    assert r.status_code==422

def test_edge_padding():
    im=Image.new('RGB',(1024,1024),(255,255,255))
    box=compute_crop_box(BOXES[0],context_scale=1.5,min_base=32)
    assert box==(-19,-18,29,30)
    crop=crop_with_padding(im,box,224)
    assert crop.getpixel((0,0))==(0,0,0)
    assert to_tensor(crop).shape==(3,224,224)

def explain(client,scenes,box,target=0):
    return client.post('/explain',files={'pre_image':('pre.png',png(scenes[0]),'image/png'),'post_image':('post.png',png(scenes[1]),'image/png')},data={'box':json.dumps(box),'target_class':str(target)})

def test_explanation_real_weights(client,scenes):
    import base64
    p=predict(client,scenes,[BOXES[0]]).json()['predictions'][0]
    r=explain(client,scenes,BOXES[0],p['class_id']);assert r.status_code==200,r.text
    data=r.json();assert data['id']==p['id'] and data['crop_box']==p['crop_box']
    assert data['target_class_id']==data['predicted_class_id']==p['class_id']
    assert data['scores']==pytest.approx(list(p['probabilities'].values()),abs=1e-6)
    assert [s['stage'] for s in data['stages']]==['layer1','layer2','layer3','layer4']
    for row in [data['original'],*data['stages']]:
        for key in ('pre_png','post_png'):
            im=Image.open(io.BytesIO(base64.b64decode(row[key])))
            assert im.size==(224,224);im.verify()
    assert all(s['raw_max']>=0 for s in data['stages'])
    assert all(p.grad is None and not p.requires_grad for p in app.state.model.parameters())
    assert all(not getattr(app.state.model.encoder,s)._forward_hooks for s in ['layer1','layer2','layer3','layer4'])
    after=predict(client,scenes,[BOXES[0]]).json()['predictions'][0]
    assert after['probabilities']==pytest.approx(p['probabilities'],abs=1e-6)

@pytest.mark.parametrize('box,target',[(dict(BOXES[0],x0=-1),0),(BOXES[0],4),(BOXES[0],-1)])
def test_invalid_explanation(client,scenes,box,target):
    assert explain(client,scenes,box,target).status_code==422
