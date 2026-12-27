"""Train GPT NANO, MicroGPT, and GPT Mini sequentially on one GPU."""
import argparse
import subprocess
import sys

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--nano-steps",type=int,default=20000)
    p.add_argument("--micro-steps",type=int,default=30000)
    p.add_argument("--mini-steps",type=int,default=40000)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--grad-accum",type=int,default=8)
    args=p.parse_args()
    plans=[
        ("gpt_nano",args.nano_steps,args.batch_size,args.grad_accum),
        ("microgpt",args.micro_steps,args.batch_size,args.grad_accum),
        ("gpt_mini",args.mini_steps,min(args.batch_size,2),max(args.grad_accum,16)),
    ]
    for name,steps,batch,accum in plans:
        command=[sys.executable,"-m","training.train","--model",name,
                 "--max-steps",str(steps),"--batch-size",str(batch),
                 "--grad-accum",str(accum)]
        if args.resume: command.append("--resume")
        print("\n==>"," ".join(command),flush=True)
        subprocess.run(command,check=True)
    print("All three training runs finished.",flush=True)

if __name__=="__main__":
    main()
