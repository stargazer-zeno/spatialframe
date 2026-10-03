"""Produce review candidates, never automatically delete or merge images."""
import argparse
from pathlib import Path
from PIL import Image, ImageOps
from mirrorframe.io import read_jsonl, safe_image, write_json, write_jsonl


def dhash(image):
    pixels=list(image.convert('L').resize((9,8)).getdata())
    value=0
    for y in range(8):
        for x in range(8): value=(value<<1)|int(pixels[y*9+x]>pixels[y*9+x+1])
    return value


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--manifest',default='artifacts/audit/manifest.jsonl')
    parser.add_argument('--images',default='data/mirrorqa_dedup_v1/images')
    parser.add_argument('--out',default='artifacts/audit/near_candidates.jsonl')
    parser.add_argument('--distance',type=int,default=4)
    args=parser.parse_args()
    rows=read_jsonl(args.manifest);features=[]
    for row in rows:
        with Image.open(safe_image(args.images,row['image'])) as image:
            features.append((dhash(image),dhash(ImageOps.mirror(image))))
    candidates=[]
    for i,a in enumerate(rows):
        for j in range(i):
            distance=(features[i][0]^features[j][0]).bit_count()
            mirrored=(features[i][0]^features[j][1]).bit_count()
            if min(distance,mirrored)<=args.distance:
                candidates.append({'a':a['sample_id'],'b':rows[j]['sample_id'],'image_a':a['image'],'image_b':rows[j]['image'],
                    'distance':distance,'mirrored_distance':mirrored,'cross_split':a['split']!=rows[j]['split'],'review_status':'pending'})
    write_jsonl(args.out,candidates)
    write_json(str(args.out)+'.summary.json',{'images':len(rows),'candidates':len(candidates),
        'cross_split_candidates':sum(r['cross_split'] for r in candidates),'threshold':args.distance,
        'method':'64-bit difference hash, original and mirrored; candidates only, not exhaustive',
        'automatic_mutations':False})
    print('candidates',len(candidates))


if __name__=='__main__':main()
