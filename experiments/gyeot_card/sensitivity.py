"""Exploratory follow-ups. Keep these outputs distinct from confirmatory comparisons."""
import argparse
from pathlib import Path
import time
import torch
from .bench import Backend, MODELS, sync, write_json, eval_generate
from .fixtures import cases

PASSAGES = {
 "ko": "월요일 오전에 기록한 회의 자료를 정리하고 있다. 담당자는 지난달 예산과 이번 달 지출을 비교한 뒤 남은 금액을 표에 적었다. "
       "두 부서는 같은 영수증을 따로 보관했으므로 합계를 낼 때 한 번만 포함해야 한다. 오후에는 완성된 표와 수정한 이유를 동료에게 보여 줄 예정이다. "
       "이 기록에서 누가 어떤 자료를 확인했고 다음에 무엇을 할지 한 문장으로 요약해 줘.",
 "en": "I am organizing the notes from our meeting on Monday morning. The coordinator compared last month's budget with this month's expenses and entered the balance in a table. "
       "Two departments kept the same receipt, so it must be counted only once. This afternoon the coordinator will show a colleague the finished table and explain the correction. "
       "Summarize who checked which records and what they plan to do next in one sentence."}


def native_template(engine,cache):
    if engine.name=="gyeot":
        def encode(text):
            return engine.encode("<|user|>"+text+"<|end|><|assistant|>")
        prompt=encode("검사")
        assert prompt[0]==engine.tokenizer.token_to_id("<|user|>") and prompt[-1]==engine.tokenizer.token_to_id("<|assistant|>")
        return encode
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(cache/engine.name,local_files_only=True,trust_remote_code=False)
    def encode(text):
        return tok.apply_chat_template([{"role":"user","content":text}],tokenize=True,add_generation_prompt=True,return_dict=False)
    probe=tok.decode(encode("Test"),skip_special_tokens=False)
    if "<|im_start|>user" not in probe or not probe.endswith("<|im_start|>assistant\n"):
        raise ValueError("chat template role boundaries missing")
    return encode


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",choices=MODELS,required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--device",default="mps")
    p.add_argument("--gyeot-path",type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    e=Backend(a.model,a.cache,a.device,a.gyeot_path)
    out=a.data/"raw"/a.model
    with torch.inference_mode():
        rows=[]
        for rep in range(-3,20):
            for lang in (("ko","en") if rep%2 else ("en","ko")):
                text=PASSAGES[lang];sync(a.device)
                t=time.perf_counter_ns()
                ids=[e.bos,*e.encode(text)]
                t1=time.perf_counter_ns()
                if len(ids)>512:
                    raise ValueError("shared paragraph exceeds cap")
                token,kv=e.decode(torch.tensor([ids],device=a.device))
                token=token.argmax(-1);sync(a.device)
                t2=time.perf_counter_ns()
                if rep>=0:
                    rows.append(dict(model=a.model,rep=rep,lang=lang,chars=len(text),bytes=len(text.encode()),tokens=len(ids),
                                     encode_ms=(t1-t)/1e6,first_ms=(t2-t)/1e6,gpu_side_ms=(t2-t1)/1e6))
                del kv,token
        write_json(out/"textlat.jsonl",rows,lines=True)
        if a.model in ("gyeot","smol-i"):
            records=eval_generate(e,cases(),native_template(e,a.cache))
            for r in records:
                r["model"]=a.model
            write_json(out/"chat.jsonl",records,lines=True)
    print(a.model,"sensitivity complete",flush=True)


if __name__=="__main__":
    main()
