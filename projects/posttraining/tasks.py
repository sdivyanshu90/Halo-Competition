"""Synthetic paired tasks, deterministic gold labels and reproducible visual evidence."""
import hashlib
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

NAMES = {"gpt": "CounterProof", "inkling": "LoopTutor", "muse": "VisualDelta"}
CHOICES = {"gpt": "YN", "inkling": "ABCD", "muse": "YN"}
SEEDS = [317, 619, 911]


def counterproof(rng, heldout=False):
    rate,cut,drop=rng.randint(2,9),rng.randint(4,15),rng.randint(1,9)
    discount=rate+drop
    old=(cut-1)*rate
    new=cut*rate-discount
    cap=drop
    policies=(["The maximum permitted drop is {k}, inclusive.", "A drop up to and including {k} is permitted.",
               "A violation occurs only above {k}.","A drop equal to {k} is within the contract.",
               "A decrease of {k} or less is allowed.", "Do not decrease by more than {k}."],
              ["The drop must stay strictly below {k}.","Reaching or exceeding {k} is a violation.",
               "A drop of {k} is already outside the contract.","The upper limit of {k} is exclusive.",
               "A fall equal to {k} is forbidden.","Any decrease of at least {k} violates the contract."])
    for strict in (False,True):
        statement=rng.choice(policies[int(strict)]).format(k=cap)
        msg=(f"Contract: {statement} A quoted invoice charges {rate} per unit and discounts {discount} "
             f"when quantity reaches {cut}. A verified execution certificate shows quantity {cut-1} costs "
             f"{old} and quantity {cut} costs {new}. The decrease is {old-new}. At this exact boundary, "
             "does the certificate demonstrate a violation? Y for a valid counterexample; N if the contract permits it.")
        yield msg,"Y" if strict else "N",[]


def looptutor(rng):
    names=rng.sample(["boxes","packs","loads","units","trays","lots","bags","racks"],3)
    first,mid,end=names
    old=rng.randint(3,17); delta=rng.choice([1,2,3]);scale=rng.randint(2,8)
    cap=old*scale+rng.choice([-1,0,1,2,20])
    fee=rng.randint(2,10)
    def values(x):
        m=min(x*scale,cap)
        return (x,m,m+fee)
    original=values(old)
    # A control is a genuine re-computation with no changed source value.
    for new in (old,old+delta):
        new_values=values(new)
        answer={k:v for k,v,w in zip(names,new_values,original) if v!=w}
        foils=[{}, dict(zip(names,new_values)), {first:new},{mid:new_values[1],end:new_values[2]},
              {first:new,mid:new*scale,end:new*scale+fee},{end:new_values[2]},
              {first:new,mid:new_values[1]},{first:new+1}]
        candidates=[answer]
        rng.shuffle(foils)
        for d in foils:
            if d not in candidates:
                candidates.append(d)
            if len(candidates)==4:break
        rng.shuffle(candidates)
        options=" ".join(f"{c}={d}." for c,d in zip("ABCD",candidates))
        prompt=(f"Repair the stored state after an edit. {mid}=min({first}*{scale},{cap}); {end}={mid}+{fee}. "
                f"Old state {dict(zip(names,original))}. New {first}={new}. Choose exactly the changed fields "
                f"and their new values, including the edited source if changed. {options} Answer A, B, C, or D.")
        yield prompt,"ABCD"[candidates.index(answer)],[]


def figure(rng, gate, bypass, variant, flip):
    # Ordered process lanes, with one optional routed edge bypassing the gate.
    im=Image.new("RGB",(448,176), "white"); pen=ImageDraw.Draw(im)
    font=ImageFont.load_default(size=16)
    xs=[64,224,380]
    if flip:xs.reverse()
    ys=[88+rng.randrange(-6,7) for _ in xs]
    pts=list(zip(xs,ys))
    def line(a,b):
        pen.line([a,b],fill="#263344",width=5)
    for a,b in zip(pts,pts[1:]):line(a,b)
    if bypass:
        y=18 if variant else 151
        for a,b in zip([pts[0],(xs[0],y),(xs[2],y)],[(xs[0],y),(xs[2],y),pts[2]]):line(a,b)
        x=xs[2]; target=ys[2]+(18 if y>ys[2] else -18)
        src=1 if y>ys[2] else -1
        pen.polygon([(x,target),(x-5,target+src*9),(x+5,target+src*9)],fill="#263344")
    for (x,y),s in zip(pts,["Start",gate,"End"]):
        pen.rectangle((x-39,y-15,x+39,y+15),fill="#edf4fa",outline="black",width=2)
        pen.text((x,y),s,font=font,anchor="mm",fill="black")
    for a,b in zip(pts,pts[1:]):
        direction=1 if b[0]>a[0] else -1
        x=b[0]-40*direction;y=b[1]
        pen.polygon([(x,y),(x-9*direction,y-4),(x-9*direction,y+4)],fill="#263344")
    return im


def visualdelta(rng):
    gate=rng.choice(["Review","Audit","Verify","Check"])
    before=bool(rng.getrandbits(1))
    after=bool(rng.getrandbits(1))
    pictures=[figure(rng,gate,b,rng.getrandbits(1),bool(rng.getrandbits(1))) for b in (before,after)]
    for i,bypass in enumerate((before,after)):
        which=("first","second")[i]
        prompt=(f"These are two versions of a workflow. Inspect the {which} diagram. "
                f"Does it include an alternate edge from Start to End that bypasses the {gate} gate? "
                "Answer Y if there is a route around the gate, or N if all routes pass through it.")
        yield prompt,("Y" if bypass else "N"),pictures


def split(family,seed,worlds):
    rows=[]
    generator={"gpt":counterproof,"inkling":looptutor,"muse":visualdelta}[family]
    for world in range(worlds):
        rng=random.Random(f"{family}/{seed}/{world}")
        items=generator(rng, heldout=seed!=73) if family=="gpt" else generator(rng)
        for item,(prompt,answer,images) in enumerate(items):
            token=hashlib.sha256(f"{family}/{seed}/{world}/{item}".encode()).hexdigest()[:12]
            rows.append({"id":token,"seed":seed,"group":world,"prompt":f"Case {token}. {prompt}",
                         "answer":answer,"images":images})
    return rows
