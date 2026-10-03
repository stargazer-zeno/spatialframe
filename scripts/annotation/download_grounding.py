"""Fetch public Grounding DINO files at a pinned revision without Hub credentials."""
import argparse,concurrent.futures,hashlib,json
from pathlib import Path
import requests
REVISION='a2bb814dd30d776dcf7e30523b00659f4f141c71'
FILES=['config.json','preprocessor_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.txt','added_tokens.json','model.safetensors']
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();root=Path(a.out);root.mkdir(parents=True,exist_ok=False)
 def get(name):
  url=f'https://huggingface.co/IDEA-Research/grounding-dino-tiny/resolve/{REVISION}/{name}'
  with requests.get(url,stream=True,timeout=60) as r:
   r.raise_for_status();tmp=root/(name+'.partial')
   with tmp.open('wb') as f:
    for chunk in r.iter_content(1024*1024):f.write(chunk)
   tmp.rename(root/name)
  return {'file':name,'url':url,'sha256':hashlib.sha256((root/name).read_bytes()).hexdigest()}
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:files=list(pool.map(get,FILES))
 (root/'download_manifest.json').write_text(json.dumps({'revision':REVISION,'files':files},indent=2))
if __name__=='__main__':main()
