"""Import only the locked E04 checkpoint from your downloaded E11 archive."""
from pathlib import Path
import argparse, hashlib, json, shutil, zipfile

ROOT=Path(__file__).resolve().parents[1]
MEMBER='models/E04_Seed_42/best_model.pt'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    expected=json.loads((ROOT/'model/model_card.json').read_text())['weights_sha256']
    target=ROOT/'model/best_model.pt'
    temp=target.with_suffix('.tmp')
    try:
        with zipfile.ZipFile(args.archive) as z:
            manifest=json.loads(z.read('sha256_manifest.json'))
            if manifest.get(MEMBER)!=expected:
                raise ValueError('Archive manifest does not match the locked E04 checkpoint.')
            h=hashlib.sha256()
            with z.open(MEMBER) as source, temp.open('wb') as out:
                for data in iter(lambda:source.read(1024*1024),b''):
                    h.update(data);out.write(data)
            if h.hexdigest()!=expected:
                raise ValueError('Checkpoint integrity check failed.')
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    print('CHECKPOINT IMPORTED AND SHA-256 VERIFIED:',target)

if __name__=='__main__': main()
