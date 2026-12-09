"""Exercise the real Compose HTTP proxy; no third-party Python dependencies."""
import base64
import json
import math
import struct
import urllib.request
import urllib.error
import uuid
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / 'disastervision_frontend/public/demo'
BASE = sys.argv[1].rstrip('/') if len(sys.argv)>1 else 'http://127.0.0.1:8080'
CLASSES = ['no-damage','minor-damage','major-damage','destroyed']

def get(path):
    with urllib.request.urlopen(BASE+path, timeout=30) as response:
        assert response.status == 200
        return response.read()

def post(path, fields, expected=200):
    boundary = uuid.uuid4().hex
    chunks = []
    for name, value in fields.items():
        chunks.append(f'--{boundary}\r\n'.encode())
        if isinstance(value, Path):
            chunks.append(f'Content-Disposition: form-data; name="{name}"; filename="{value.name}"\r\nContent-Type: image/png\r\n\r\n'.encode())
            chunks.append(value.read_bytes())
        else:
            chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
            chunks.append(value.encode())
        chunks.append(b'\r\n')
    chunks.append(f'--{boundary}--\r\n'.encode())
    req = urllib.request.Request(BASE+path, data=b''.join(chunks), headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})
    try:
        with urllib.request.urlopen(req,timeout=310) as response:
            assert response.status == expected
            return json.load(response)
    except urllib.error.HTTPError as error:
        if error.code != expected:
            raise RuntimeError(f'{path}: HTTP {error.code} {error.read().decode(errors="replace")}') from error
        return json.load(error)

def check_png(value):
    raw = base64.b64decode(value, validate=True)
    assert raw[:8] == b'\x89PNG\r\n\x1a\n'
    assert struct.unpack('>II', raw[16:24]) == (224,224)

def main():
    assert b'DisasterVision' in get('/')
    for f in ('pre.png','post.png','boxes.json'):
        assert get('/demo/'+f) == (DEMO/f).read_bytes()
    print('PASS: frontend and synthetic demo assets')
    h=json.loads(get('/api/health'))
    assert h['model_loaded'] and h['device']=='cpu' and h['checkpoint']=='E04_Seed_42'
    card=json.loads(get('/api/model'))
    assert card['checkpoint']=='E04_Seed_42' and card['scores_calibrated'] is False
    print('PASS: model readiness and metadata via proxy')
    boxes=json.loads((DEMO/'boxes.json').read_text())
    images={'pre_image':DEMO/'pre.png','post_image':DEMO/'post.png'}
    p=post('/api/predict',{**images,'boxes':json.dumps(boxes)})
    assert p['checkpoint']=='E04_Seed_42' and p['buildings']==len(boxes)==2
    assert p['image_size']==[1024,1024] and p['scores_calibrated'] is False
    assert p['warning']
    assert [x['id'] for x in p['predictions']]==[b['id'] for b in boxes]
    counts=Counter(x['damage_label'] for x in p['predictions'])
    assert p['counts']=={c:counts[c] for c in CLASSES}
    for x in p['predictions']:
        scores=[x['probabilities'][c] for c in CLASSES]
        assert all(math.isfinite(s) and 0<=s<=1 for s in scores)
        assert abs(sum(scores)-1)<1e-5
        assert x['confidence']==max(scores) and x['class_id']==scores.index(max(scores))
        assert x['damage_label']==CLASSES[x['class_id']]
    assert [x['damage_label'] for x in p['predictions']]==['no-damage','no-damage']
    for x, expected in zip(p['predictions'],[0.9918930530548096,0.9759814143180847]):
        assert abs(x['confidence']-expected)<0.002, 'Unexpected score drift; investigate before release.'
    print('PASS: two predictions match previous Windows smoke test (score tolerance 0.2 percentage points)')
    first=p['predictions'][0]
    e=post('/api/explain',{**images,'box':json.dumps(boxes[0]),'target_class':str(first['class_id'])})
    assert e['id']==first['id'] and e['crop_box']==first['crop_box']
    assert e['checkpoint']==p['checkpoint'] and e['target_class_id']==first['class_id']==e['predicted_class_id']
    assert abs(e['target_score']-first['confidence'])<1e-5
    assert [s['stage'] for s in e['stages']]==['layer1','layer2','layer3','layer4']
    for row in [e['original'],*e['stages']]:
        for key in ('pre_png','post_png'):
            check_png(row[key])
    print('PASS: live Grad-CAM, four stages and ten PNG images')
    post('/api/predict',{**images,'boxes':'[]'},expected=422)
    print('PASS: invalid request rejected through proxy')
    print('ALL DOCKER HTTP SMOKE CHECKS PASSED')

if __name__=='__main__':
    main()
