"""Build a blind AV2 review page or import successive human response exports.

Usage: RUN SPLIT NEW_OUTPUT [RESPONSES...]. Never send labels to the form.
Modified AV2 frames © 2021 Argo AI, LLC, CC BY-NC-SA 4.0.
"""
import base64
import io
from pathlib import Path
import sys

from PIL import Image

from v4_s1_history import digest
from v4_s1_packet import read,save,dumps
from v4_s1_review import HTML,merge_responses
from v4_s1_verify import filehash,require

PAGE=HTML.replace('身体左右按人物自身，画面左右按图像竖直中线。无法确定主体、关键点或题意时',
    '车内视角按车头朝向判断另一辆车位于本车哪侧。图像视角比较两个圆环在画面中的横向位置。'
    '颜色指圆环。车头朝向不明、标记错误、遮挡严重或题意不清时').replace(
    'COCO 2017','Argoverse 2 © 2021 Argo AI, LLC · 已加标记和压缩').replace(
    'by/2.0/','by-nc-sa/4.0/').replace('CC BY 2.0','CC BY-NC-SA 4.0').replace(
    '原图来源','数据来源').replace('SpatialFrame ·','SpatialFrame AV2 ·').replace(
    "a.download=data.split","a.download='av2-'+data.split").replace(
    'height:43vh','height:54vh').replace('人物不唯一、关键点遮挡','圆环错位、车辆遮挡').replace(
    '<section><img','<section><small>单击图片可切换大图，横向滑动查看细节。</small><img onclick="this.style.maxWidth=this.style.maxWidth?\'\':\'none\';this.style.height=this.style.height?\'\':\'auto\'"')


def page(run,split,dest,*responses):
    require(split in ('dev','reserved'),'invalid split')
    folder=run/'cohort'
    seal=filehash(folder/'manifest.json')
    manifest=read(folder/'manifest.json')
    def load(kind):
        name=f'{split}.{kind}.json'
        require(filehash(folder/name)==manifest['files'][name],'bad cohort')
        return read(folder/name)
    groups=load('review')
    pub={r['id']:r for r in load('public')}
    labels={r['id']:('left','right')[r['answer']] for r in load('private')} if responses else {}
    status=merge_responses(groups,labels,seal,split,map(read,responses))
    dest.mkdir()
    save(dest/'status.json',status)
    if not status['pending']:
        return
    items=[]
    for uid in status['pending']:
        row=pub[uid]
        sha=row['image_sha256']
        data=(folder/'marked'/(sha+'.png')).read_bytes()
        require(digest(data)==sha,'bad marked input')
        jpeg=io.BytesIO()
        Image.open(io.BytesIO(data)).save(jpeg,'JPEG',quality=90,subsampling=0)
        items.append(dict(id=uid,question=row['question'],source='https://www.argoverse.org/av2.html',
                          image='data:image/jpeg;base64,'+base64.b64encode(jpeg.getvalue()).decode()))
    payload=dumps(dict(items=items,seal=seal,split=split)).replace('</','<\\/')
    (dest/(split+'.html')).write_text(PAGE.replace('PAYLOAD',payload))


if __name__=='__main__':
    page(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),*map(Path,sys.argv[4:]))
