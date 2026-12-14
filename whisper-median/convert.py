from pathlib import Path
from checkpoint import model
from ctranslate2.converters import TransformersConverter
import shutil,sys,torch

torch.set_num_threads(1)
source=Path(sys.argv[1]);pt=Path(sys.argv[2])
out=Path("hf")
out.mkdir(exist_ok=False)
for f in source.glob('*.json'):
    shutil.copy(f,out/f.name)
m,fe=model(source,pt)
m.save_pretrained(out,safe_serialization=True)
print("Model exported",flush=True)
TransformersConverter(str(out.absolute())).convert('tiny.en',force=False,quantization='float32')
for name in ('preprocessor_config.json','tokenizer.json'):
    shutil.copy(source/name,Path('tiny.en')/name)
