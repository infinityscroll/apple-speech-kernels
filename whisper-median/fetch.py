"""Public reproducibility inputs for the generation tests, test-clean."""
from pathlib import Path
import urllib.request, hashlib, shutil
ROOT = Path("assets")
HF = "https://huggingface.co/openai/whisper-tiny.en/resolve/87c7102498dcde7456f24cfd30239ca606ed9063/"
OPENAI = "d3dd57d32accea0b295c96e26691aa14d8822fac7d9d27d5dc00b4ca2826dd03"
config = {
    'config.json':'b5366317df280f79e6cc366f259f379674f81a8721d458acf2e00680ccb10b1d',
    'generation_config.json':'38744c19d5cede6ff4dab5079c6d6ddc02ca726960bbef208fb602ad5a030eab',
    'preprocessor_config.json':'9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666',
    'tokenizer.json':'5eb60cec1e77aeeb6869a2bb5a8e01a84c3fe5d072d75369343021fe6f5310d0',
    'tokenizer_config.json':'14f84bdf4b9ecdbd4738ddc81c17a1baedfc02bb93c6e049c951e15a1b40b70d',
}
archives = {
    'test-clean':'39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23',
}
def fetch(name, url, digest):
    path=ROOT/name
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path if path.exists() else path.with_suffix(path.suffix+'.part')
    if not path.exists():
        with urllib.request.urlopen(url,timeout=240) as src, tmp.open('wb') as dst:
            shutil.copyfileobj(src,dst)
    with tmp.open('rb') as src:
        if hashlib.file_digest(src,'sha256').hexdigest()!=digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
    if tmp!=path: tmp.rename(path)
    return path

if __name__=="__main__":
    for name, digest in config.items():
        fetch("model/"+name, HF+name,digest)
    fetch('tiny.en.pt',f'https://openaipublic.blob.core.windows.net/main/whisper/models/{OPENAI}/tiny.en.pt',OPENAI)
    for split,digest in archives.items():
        file=fetch(split+'.tar.gz',f'https://www.openslr.org/resources/12/{split}.tar.gz',digest)
