"""Check A/B/C/D suffixes on actual training templates without loading model weights.

python -B scripts/mq140_tokens.py q4|q8|iv INPUTS PIN MQ8 MODELS NEW
Also reconstruct unpadded Qwen lengths for the 24 additional hand questions.
"""
import argparse
import importlib.util
import os
from pathlib import Path
import sys

from mq8_data import digest,dump,checked
from mq16_features import prompt
from mq77_policy import require
from mq140_inputs import bound,MODELS
import mq139_native as api


def letter_tokens(tok):
    labels = [tok.encode(c,add_special_tokens=False) for c in "ABCD"]
    require(all(len(v)==1 for v in labels) and len({v[0] for v in labels})==4,"single letters")
    return [v[0] for v in labels]


def setup(key,teacher,models):
    import transformers
    if key=="iv":
        import mq91_backend as iv
        path=models/"InternVL3.5-8B"
        iv.verify(path)
        tok=iv.tokenizer(path)
        mod=importlib.util.spec_from_file_location("mq140_iv_template",path/"conversation.py")
        template=importlib.util.module_from_spec(mod)
        sys.modules[mod.name]=template
        mod.loader.exec_module(template)
        conv=template.get_conv_template("internvl2_5")
        require(transformers.__version__=="4.57.3","InternVL environment")
        return tok,lambda q:iv.message(conv,q,1),iv.REVISION,None
    from mq34_vlm import processor,settings
    cfg=settings(teacher,key)
    pro=processor(models,cfg)
    def template(text):
        msg=[dict(role="user",content=[dict(type="image"),dict(type="text",text=text)])]
        return pro.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    return pro.tokenizer,template,cfg["revision"],pro


def main(model,folder,pin,teacher,models,out):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="","CPU only")
    import torch,transformers
    torch.set_num_threads(1)
    rows=bound(folder,pin)
    tok,format_text,revision,pro=setup(model,teacher,models)
    letters=letter_tokens(tok)
    require(letters[:2]==[32,33],"A/B mapping")
    count=0
    for r in rows:
        if len(r["options"])!=4:
            continue
        for shift in range(4):
            q=prompt(dict(question=r["question"],options=api.options_at(r,shift)),"native")
            prefix=format_text(q)
            ids=tok.encode(prefix,add_special_tokens=False)
            for c,v in zip("ABCD",letters,strict=True):
                require(tok.encode(prefix+c,add_special_tokens=False)==ids+[v],"contextual letter")
            count+=1
    require(count==2696,"four-choice orders")
    lengths={}
    if pro is not None:
        from PIL import Image
        from mq57_capture import batch
        lookup={r["id"]:r for r in checked(teacher,"public.jsonl","inputs.seal.json")}
        for row in rows:
            if row["block"]!="side":
                continue
            raw=lookup[row["key"]]
            path=Path(raw["image"])
            require(digest(path)==row["sha"],"unverified image")
            with Image.open(path) as im:
                rgb=im.convert("RGB")
            args=[(rgb,prompt(row,m)) for m in ("native","swap")]
            b=batch(pro,args)
            n=b["attention_mask"].sum(1).tolist()
            require(len(n)==2 and min(n)>0 and b["input_ids"].device.type=="cpu","lengths")
            lengths[row["uid"]]=n
        require(len(lengths)==24,"side rows")
    report=dict(model=model,revision=revision,torch=str(torch.__version__),transformers=transformers.__version__,
                slots=letters,orders=count,checks=count*4,extra_lengths=len(lengths))
    out.mkdir()
    dump(out/"summary.json",report)
    dump(out/"counts.json",lengths)
    dump(out/"seal.json",dict(code=digest(Path(__file__)),inputs=pin,
         files={k:digest(out/k) for k in ("summary.json","counts.json")}))
    print(report,digest(out/"seal.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=MODELS)
    for k in ("folder","pin","teacher","models","out"):
        p.add_argument(k,type=str if k=="pin" else Path)
    main(**vars(p.parse_args()))
