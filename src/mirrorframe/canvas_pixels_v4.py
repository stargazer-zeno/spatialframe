"""Read only RGB pixels in SymPL-style 512px canvases.

Called by S3e inference and audit. No object locations, output traces,
scene identities, questions or rendering parameters enter the decoder.
Index 0 means yellow (one red dot) or red (two dots), 1 black or blue.
"""
from PIL import Image
import numpy as np

RED,BLUE,YELLOW,BLACK = (255,0,0),(0,0,255),(255,255,0),(0,0,0)
VARIANTS = ('original','rotate','exchange','both')


def palette(image):
    if image.mode!='RGB' or image.size!=(512,512):
        raise ValueError('expected a lossless RGB canvas')
    items=image.getcolors(maxcolors=4)
    if items is None:
        raise ValueError('extra colors')
    counts={color:n for n,color in items}
    if set(counts) not in ({BLACK,YELLOW,RED},{BLACK,YELLOW,RED,BLUE}):
        raise ValueError('unknown palette')
    return counts


def exchange(image):
    """Invert the relational answer, retaining positions and dot count."""
    two=BLUE in palette(image)
    if two:
        r,g,b=image.split()
        # Swap only solid blue and red. Yellow and black remain unchanged.
        return Image.composite(image,Image.merge('RGB',(b,g,r)),g)
    r,g,b=image.split()
    fg=Image.fromarray(np.bitwise_xor(np.asarray(r),np.asarray(g)))
    inv=g.point([255-k for k in range(256)])
    return Image.composite(image,Image.merge('RGB',(inv,inv,b)),fg)


def variants(image):
    other=exchange(image)
    rotate=Image.Transpose.ROTATE_180
    return (image,image.transpose(rotate),other,other.transpose(rotate))


def local_vote(image,color):
    """Estimate background by a thin ring just beyond the observable disk."""
    mask=image.getchannel('B') if color==BLUE else Image.fromarray(
        np.bitwise_xor(np.asarray(image.getchannel('R')),np.asarray(image.getchannel('G'))))
    l,t,r,b=mask.getbbox()
    if r-l!=b-t or (r-l)%2==0:
        return 0
    radius=(r-l)//2
    cx,cy=l+radius,t+radius
    span=radius+4
    x,y=max(0,cx-span),max(0,cy-span)
    a=np.asarray(image.crop((x,y,min(image.width,cx+span+1),min(image.height,cy+span+1))))
    dy,dx=np.ogrid[y-cy:y-cy+a.shape[0],x-cx:x-cx+a.shape[1]]
    d=dx*dx+dy*dy
    ring=(d>(radius+1)**2)&(d<=span**2)
    yellow=a[:,:,1]==255
    black=(a[:,:,0]==0)&(a[:,:,2]==0)
    return int(np.count_nonzero(yellow&ring)-np.count_nonzero(black&ring))


def read(image):
    counts=palette(image)
    two=BLUE in counts
    votes=[local_vote(image,RED)]
    if two:
        votes.append(local_vote(image,BLUE))
    # Require opposite sides when both dots are present. Reject ties.
    valid=all(votes) and (not two or votes[0]*votes[1]<0)
    return dict(two=two,votes=votes,answer=int(votes[0]<0) if valid else None,
                yellow=counts[YELLOW],black=counts[BLACK])


def captions(two):
    if two:
        return ('The red dot is in the yellow area. The blue dot is in the black area.',
                'The blue dot is in the yellow area. The red dot is in the black area.')
    return ('The red dot is in the yellow area.', 'The red dot is in the black area.')
