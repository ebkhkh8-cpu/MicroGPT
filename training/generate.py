"""Generate text from a trained MicroGPT-family checkpoint."""
import argparse
import torch
from tokenizers import Tokenizer
from models.model import MicroGPTModel
from models.configs import MODEL_CONFIGS

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=MODEL_CONFIGS,required=True)
    p.add_argument("--checkpoint",default=None)
    p.add_argument("--tokenizer",default="tokenizer/tokenizer.json")
    p.add_argument("--prompt",default="Привет! Расскажи короткую историю.")
    p.add_argument("--tokens",type=int,default=120)
    p.add_argument("--temperature",type=float,default=0.8)
    p.add_argument("--top-k",type=int,default=50)
    args=p.parse_args()
    if not torch.cuda.is_available():
        device="cpu"
    else:
        device="cuda"
    cfg=MODEL_CONFIGS[args.model]
    path=args.checkpoint or f"outputs/{args.model}/latest.pt"
    state=torch.load(path,map_location=device,weights_only=False)
    model=MicroGPTModel(cfg).to(device)
    model.load_state_dict(state["model"])
    tok=Tokenizer.from_file(args.tokenizer)
    prompt_ids=tok.encode(args.prompt).ids
    if not prompt_ids: prompt_ids=[tok.token_to_id("<unk>") or 0]
    idx=torch.tensor([prompt_ids],dtype=torch.long,device=device)
    output=model.generate(idx,args.tokens,args.temperature,args.top_k)[0].tolist()
    print(tok.decode(output))

if __name__=="__main__":
    main()
