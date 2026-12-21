#!/usr/bin/env python3
import argparse
import base64
import io
import random
import statistics
import sys
import time
from collections import defaultdict

try:
    import numpy as np
    from PIL import Image
except ImportError as e:
    raise SystemExit("Requires the image's existing numpy and Pillow: " + str(e))

def scene():
    rng = np.random.default_rng(20269031)
    h = w = 4096
    a = np.empty((h,w,3),dtype=np.uint8)
    x = np.arange(w,dtype=np.int32)[None,:]
    for y0 in range(0,h,64):
        y = np.arange(y0,y0+64,dtype=np.int32)[:,None]
        field = 50 + (x*85//w) + (y*65//h) + ((x//77+y//113)%2)*18
        for ch in range(3):
            noise = rng.integers(-45,46,size=field.shape,dtype=np.int16)
            a[y0:y0+64,:,ch] = np.clip(field+noise+(ch-1)*14,0,255)
    return a

def pillow(im, level):
    f = io.BytesIO()
    opts = {} if level is None else {"compress_level":level}
    im.save(f,format="PNG",**opts)
    return f.getvalue()

def check(raw, a):
    with Image.open(io.BytesIO(raw)) as im:
        return (im.format=="PNG" and im.mode=="RGB" and im.size==(4096,4096)
                and np.array_equal(np.asarray(im),a))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rounds",type=int,default=3)
    p.add_argument("--warmup",type=int,default=1)
    args = p.parse_args()
    if args.rounds < 1 or args.warmup < 0:
        p.error("invalid iteration count")
    a = scene()
    im = Image.fromarray(a)
    enc = {"PIL-default(6)":lambda: pillow(im,None),
           "PIL-1":lambda: pillow(im,1), "PIL-0":lambda: pillow(im,0)}
    b64s = {"stdlib":base64.b64encode}
    try:
        import pybase64
        b64s["pybase64"] = pybase64.b64encode
    except (ImportError,OSError) as e:
        print("SKIP pybase64",type(e).__name__,file=sys.stderr)
    try:
        from vllm_omni.entrypoints.openai.image_api_utils import encode_png_uncompressed
    except Exception as e:
        print("SKIP installed encode_png_uncompressed",type(e).__name__,str(e)[:120],file=sys.stderr)
    else:
        enc["omni-stored"] = lambda: encode_png_uncompressed(im)

    series = defaultdict(list)
    order = random.Random(812)
    ok = True
    for r in range(-args.warmup,args.rounds):
        methods = list(enc)
        order.shuffle(methods)
        for name in methods:
            t = time.perf_counter()
            raw = enc[name]()
            png_ms = (time.perf_counter()-t)*1000
            png_ok = check(raw,a)
            bases = list(b64s)
            order.shuffle(bases)
            for bname in bases:
                t = time.perf_counter()
                b = b64s[bname](raw)
                b64_ms = (time.perf_counter()-t)*1000
                decoded_ok = check(base64.b64decode(b,validate=True),a)
                equal = png_ok and decoded_ok
                ok &= bool(equal)
                if r >= 0:
                    series[name,bname].append((png_ms,b64_ms,len(raw),len(b),equal))
                del b
            del raw

    print("encoder\tbase64\tPNG_ms\tb64_ms\tsum_ms\tPNG_MB\tb64_MB\tall_pixels_equal")
    for key, rows in sorted(series.items()):
        med = statistics.median
        print("%s\t%s\t%.2f\t%.2f\t%.2f\t%.4f\t%.4f\t%s" %
              (*key,med(v[0] for v in rows),med(v[1] for v in rows),med(v[0]+v[1] for v in rows),
               rows[0][2]/1e6,rows[0][3]/1e6,all(v[4] for v in rows)))
    return 0 if ok else 1

if __name__ == "__main__":
    raise SystemExit(main())
