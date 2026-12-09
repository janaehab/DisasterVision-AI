"""Create artificial image fixtures for API smoke tests, not real disaster imagery."""
from pathlib import Path
import json
from PIL import Image,ImageDraw

out=Path(__file__).resolve().parents[1]/'demo';out.mkdir(exist_ok=True)
pre=Image.new('RGB',(1024,1024),(86,115,84));draw=ImageDraw.Draw(pre)
draw.rectangle((80,90,180,180),fill=(170,160,143));draw.rectangle((500,500,600,590),fill=(190,180,160))
post=pre.copy();draw=ImageDraw.Draw(post);draw.rectangle((500,500,600,590),fill=(110,100,92));draw.line((500,500,600,590),fill=(40,40,40),width=8)
pre.save(out/'pre.png');post.save(out/'post.png');(out/'boxes.json').write_text(json.dumps([{'id':'building-1','x0':80,'y0':90,'x1':180,'y1':180},{'id':'building-2','x0':500,'y0':500,'x1':600,'y1':590}]))
print('Synthetic smoke-test fixtures saved:',out)
