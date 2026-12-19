"""Derive XORWOW jump polynomials and verify all original cuRAND matrices."""
from pathlib import Path
import argparse
import re
parser=argparse.ArgumentParser()
parser.add_argument("--precalc", required=True, help="Original NVIDIA curand_precalc.h")
args=parser.parse_args()
mask=(1<<32)-1
def step(v):
 w=[(v>>(32*i))&mask for i in range(5)];t=w[0]^(w[0]>>2);r=(w[4]^(w[4]<<4))^(t^(t<<1));return (v>>32)|((r&mask)<<128)
basis={};v=1
for i in range(160):
 x=v;c=1<<i
 while x:
  b=x.bit_length()-1
  if b in basis:x^=basis[b][0];c^=basis[b][1]
  else:basis[b]=(x,c);break
 assert x
 v=step(v)
r=0
while v:
 b=v.bit_length()-1;v^=basis[b][0];r^=basis[b][1]
poly=(1<<160)|r
print('characteristic',hex(poly))
def square(p):
 x=sum(((p>>i)&1)<<(2*i) for i in range(160))
 while x.bit_length()>160:x^=poly<<(x.bit_length()-161)
 return x
powers=[];p=2
for i in range(131):powers.append(p);p=square(p)
def apply(p,v):
 out=0
 for i in range(160):
  if (p>>i)&1:out^=v
  v=step(v)
 return out
ref=Path(args.precalc).read_text()
for name,base in [('precalc_xorwow_matrix',67),('precalc_xorwow_offset_matrix',0)]:
 block=ref.split('unsigned int '+name+'[32][800] = {',1)[1].split('};',1)[0]
 vals=[int(x) for x in re.findall(r'(\d+)UL',block)]
 assert len(vals)==25600,len(vals)
 for matrix in range(32):
  p=powers[base+2*matrix]
  for bit in range(160):
   want=sum(vals[matrix*800+bit*5+i]<<(32*i) for i in range(5));got=apply(p,1<<bit)
   assert want==got,(name,matrix,bit)
 print(name,'all 32 matrices x 160 basis vectors MATCH')
header=Path(__file__).resolve().parents[2]/'include/helios/curand_compat.h'
text=header.read_text()
for power, body in re.findall(r'case (\d+): (.*?)return;',text):
 if not all(f'p[{i}]' in body for i in range(5)):continue
 words=[int(x,16) for x in re.findall(r'0x([0-9a-f]+)u',body)]
 assert sum(word<<(32*i) for i,word in enumerate(words))==powers[int(power)]
print('All compatibility header jump constants MATCH derived polynomials')
