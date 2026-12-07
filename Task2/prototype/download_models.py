"""Download openly licensed CPU models once; record exact upstream revisions."""
from pathlib import Path
import os
import json
import argparse
BASE=Path(__file__).resolve().parent
os.environ.setdefault('HF_HOME',str(BASE.parents[2]/'.model_cache'))
os.environ.setdefault('HF_HUB_DISABLE_XET','1')
from huggingface_hub import HfApi, snapshot_download


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=BASE.parents[2]/'.models')
    parser.add_argument('--compare-base',action='store_true',help='Download optional FLAN-T5-base for a documented generation comparison.')
    args=parser.parse_args()
    lock_path=BASE/'model_revisions.json'
    # Reuse exact revisions so later downloads do not silently change
    # the evaluated models.
    locked=json.loads(lock_path.read_text()) if lock_path.exists() else {}
    records={}
    if args.compare_base:
        repo='google/flan-t5-base'
        comparison_lock=BASE/'comparison_model_revision.json'
        revision=json.loads(comparison_lock.read_text())['revision'] if comparison_lock.exists() else HfApi().model_info(repo).sha
        snapshot_download(repo,revision=revision,local_dir=args.directory/'generator_base',
                          allow_patterns=['*.json','*.txt','*.model','*.safetensors','README.md','LICENSE'],max_workers=2)
        (BASE/'comparison_model_revision.json').write_text(json.dumps({'repository':repo,'revision':revision,'license':'Apache-2.0'},indent=2))
        return
    for key,repo in [('embedding','sentence-transformers/all-MiniLM-L6-v2'),('generator','google/flan-t5-small')]:
        revision=locked.get(key,{}).get('revision') or HfApi().model_info(repo).sha
        destination=args.directory/key
        # Fetch CPU inference files and notices, excluding alternate
        # runtime exports.
        snapshot_download(repo,revision=revision,local_dir=destination,
                          allow_patterns=['*.json','*.txt','*.model','*.safetensors','README.md','LICENSE','LICENSE.txt'],
                          ignore_patterns=['onnx/*','openvino/*'],max_workers=2)
        records[key]={'repository':repo,'revision':revision,'license':'Apache-2.0'}
        print(key,revision,flush=True)
    lock_path.write_text(json.dumps(records,indent=2),encoding='utf-8')


if __name__=='__main__':main()
