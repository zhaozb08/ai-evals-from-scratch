from pathlib import Path
import urllib.request as u,sys,os
p=Path(__file__).resolve().parents[1]/'model'
p.mkdir(exist_ok=True)
for file in ['config.json','tokenizer.json','tokenizer_config.json','LICENSE']:
 if not (p/file).exists():u.urlretrieve('https://huggingface.co/Qwen/Qwen3-4B/resolve/1cfa9a7208912126459214e8b04321603b3df60c/'+file,p/file)
w=Path(sys.argv[1]).resolve()
if not (p/'model.safetensors').exists():os.link(w,p/'model.safetensors')
