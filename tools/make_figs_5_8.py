#!/usr/bin/env python3
"""5.8 的调试练习。只使用本地训练结果与随机初始化的微型参考架构。"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def reference(model):
    """让两条计算路径读取同一组参数。未下载或加载预训练模型。"""
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
    c = model.cfg
    if c.modern:
        cfg = LlamaConfig(vocab_size=256,hidden_size=c.width,intermediate_size=model.blocks[0].up.out_features,
                          num_attention_heads=c.heads,num_key_value_heads=c.kv,num_hidden_layers=c.layers,
                          max_position_embeddings=c.context,rms_norm_eps=1e-5,tie_word_embeddings=True)
        assert cfg.rope_parameters["rope_theta"] == 10000
        cfg._attn_implementation = "eager"
        ref = LlamaForCausalLM(cfg).eval()
        body = ref.model
        layers = body.layers
        body.embed_tokens.load_state_dict(model.token.state_dict())
        body.norm.load_state_dict(model.norm.state_dict())
        for a,b in zip(model.blocks,layers,strict=True):
            for src,dst in [(a.n1,b.input_layernorm),(a.n2,b.post_attention_layernorm),
                            (a.attn.q,b.self_attn.q_proj),(a.attn.k,b.self_attn.k_proj),
                            (a.attn.v,b.self_attn.v_proj),(a.attn.out,b.self_attn.o_proj),
                            (a.gate,b.mlp.gate_proj),(a.up,b.mlp.up_proj),(a.down,b.mlp.down_proj)]:
                dst.load_state_dict(src.state_dict())
    else:
        cfg = GPT2Config(vocab_size=256,bos_token_id=None,eos_token_id=None,n_embd=c.width,n_head=c.heads,n_layer=c.layers,n_positions=c.context,
                         activation_function="gelu_new",layer_norm_epsilon=1e-5,tie_word_embeddings=True)
        cfg._attn_implementation = "eager"
        ref = GPT2LMHeadModel(cfg).eval()
        body = ref.transformer
        layers = body.h
        body.wte.load_state_dict(model.token.state_dict())
        body.wpe.load_state_dict(model.position.state_dict())
        body.ln_f.load_state_dict(model.norm.state_dict())
        for a,b in zip(model.blocks,layers,strict=True):
            b.ln_1.load_state_dict(a.n1.state_dict())
            b.ln_2.load_state_dict(a.n2.state_dict())
            qkv = [a.attn.q,a.attn.k,a.attn.v]
            b.attn.c_attn.weight.copy_(torch.cat([l.weight for l in qkv]).T)
            b.attn.c_attn.bias.copy_(torch.cat([l.bias for l in qkv]))
            for src,dst in [(a.attn.out,b.attn.c_proj),(a.up,b.mlp.c_fc),(a.down,b.mlp.c_proj)]:
                dst.weight.copy_(src.weight.T)
                dst.bias.copy_(src.bias)
    assert torch.equal(ref.lm_head.weight,model.token.weight)
    assert sum(p.numel() for p in ref.parameters()) == sum(p.numel() for p in model.parameters())
    return ref, layers


def inspect_model(model,x):
    import torch
    def error(a,b):
        return float((a-b).abs().max())
    model.eval()
    trace = []
    z = model(x,trace=trace)[0]
    changed = x.clone()
    changed[:,64:] = (changed[:,64:]+1)%256
    z2 = model(changed)[0]
    result = dict(prefix=error(z[:,:64],z2[:,:64]),suffix=error(z[:,64:],z2[:,64:]))
    assert result["prefix"]==0 and result["suffix"]>0
    cache = model(x[:,:96])[1]
    result["chunk"] = error(model(x[:,96:],cache)[0],z[:,96:])
    assert result["chunk"] < 1e-4
    if not model.cfg.qknorm:
        ref, layers = reference(model)
        captured = []
        def append(_, __, out):
            captured.append(out[0] if isinstance(out,tuple) else out)
        hooks = [layer.register_forward_hook(append) for layer in layers]
        try:
            other = ref(input_ids=x,use_cache=False).logits
        finally:
            for hook in hooks:
                hook.remove()
        result["layers"] = [error(a,b) for a,b in zip(trace,captured,strict=True)]
        result["logits"] = error(z,other)
        assert max(*result["layers"],result["logits"]) < 1e-4
    return result


def bookshop():
    """窄任务的留出组合。每个名字及书号在训练中出现，测试专用组合从未出现。"""
    import torch
    from train_book_5_8 import Config,GPT,ce
    torch.manual_seed(581)
    m = GPT(Config())
    train, test = [], []
    for i,name in enumerate(("Lina","Mira","Rose","Noah","John","Lily","Anna","Hugo")):
        for j,title in enumerate("ABCD"):
            prompt = f"{name} wants book {title}. ".encode()
            reply = f"Please give book {title} to {name}.\n".encode()
            (test if i%4==j else train).append((prompt,reply))
    rng = torch.Generator().manual_seed(3)
    examples = torch.tensor([list(p+r) for p,r in train])
    opt = torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=0.)
    for _ in range(500):
        z = examples[torch.randint(len(train),(8,),generator=rng)]
        loss = ce(m(z[:,:-1])[0],z[:,1:])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
        opt.step()
    rows = []
    for p,r in test:
        answer = m.generate(p,len(r),temp=.8,seed=0)
        rows.append(dict(prompt=p.decode(),expected=r.decode(),actual=answer.decode(errors="replace"),correct=r==answer))
    return rows


def experiment(source, work):
    import torch
    import transformers
    from train_book_5_8 import Config,GPT,prepare,ce,train,read_checkpoint
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    stream = prepare("play",source,work)
    base, state = read_checkpoint(work/"play.pt")
    assert state["step"] == 1200 and state["stream"] == stream.info
    result = dict(torch=str(torch.__version__),transformers=transformers.__version__)
    torch.manual_seed(58)
    tiny = GPT(Config(dropout=0.))
    x,y = stream.batch([0],128)
    opt = torch.optim.AdamW(tiny.parameters(),lr=.003,weight_decay=0.)
    result["single"] = []
    for step in range(201):
        logits, _ = tiny(x)
        loss = ce(logits,y)
        if step in [0,10,50,100,200]:
            result["single"].append(dict(step=step,loss=float(loss.detach()),
                                         hits=int((logits.argmax(-1)==y).sum())))
        if step<200:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    assert result["single"][-1]["hits"] == 128

    with TemporaryDirectory() as td:
        dest = Path(td)/"test.pt"
        settings = (8, .002, 2, 58)
        torch.manual_seed(58)
        full = GPT(Config())
        expected = train(full,stream,*settings)[0]
        torch.manual_seed(58)
        train(GPT(Config()),stream,*settings,destination=dest,until=3)
        resumed = GPT(Config())
        actual = train(resumed,stream,*settings,resume=dest)[0]
        result["resume_max"] = max(float((a-b).abs().max().detach())
                for a,b in zip(full.parameters(),resumed.parameters(),strict=True))
        assert expected == actual and result["resume_max"]==0

    x,_ = stream.batch([0,128],128,split=1)
    with torch.no_grad():
        result["base"] = inspect_model(base,x)
    for name,cfg in [("narrow", Config(width=32)),("modern",Config(modern=True,kv=2)),
                     ("qknorm",Config(modern=True,kv=2,qknorm=True))]:
        torch.manual_seed(58)
        m = GPT(cfg)
        history = train(m,stream,1200,.002,60,58,until=200)[0]
        row = dict(history=history,parameters=sum(p.numel() for p in m.parameters()))
        if name!="narrow":
            with torch.no_grad():
                row.update(inspect_model(m,x))
        result[name] = row
    result['bookshop'] = bookshop()
    return result


def plot(metrics,folder):
    parts = []
    def text(x,y,t):
        parts.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:30px">{t}</text>')
    text(360,37,"每字节验证损失")
    for n in range(2,7):
        y = 81+71*(6-n)
        parts.append(f'<path class="axis" d="M75 {y} H645"/>')
        text(44,y+9,n)
    for n in (0,300,600,900,1200):
        text(75+570*n//1200,414,n)
    for i,(name,title,color) in enumerate([("play","剧本","ca"),("web","网页","cb")]):
        points = [(75+570*r["step"]/1200,81+71*(6-r["valid"])) for r in metrics[name]["history"] if r["step"]%100==0]
        curve = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
        parts.append(f'<polyline points="{curve}" class="ln" style="fill:none"/>')
        for x,y in points+[(90+i*168,464)]:
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="8" class="{color}"/>')
        text(147+i*168,473,title)
    text(555,473,"横轴为更新步数")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 506" role="img" '
           'aria-label="分别从相同初始模型训练，剧本和网页的验证损失前两百步下降最快。" style="min-width:0">'
           +"".join(parts)+"</svg>\n")
    folder.mkdir(exist_ok=True,parents=True)
    (folder/"loss.svg").write_text(svg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("work", nargs="?", type=Path)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    results = args.output/"docs/experiments/5-8"
    if not args.plot:
        if not args.work:
            p.error("请提供语料和运行目录")
        record = experiment(args.source,args.work)
        results.mkdir(exist_ok=True,parents=True)
        for name in ("play","web","extended"):
            (results/(name+".json")).write_bytes((args.work/(name+".json")).read_bytes())
        (results/"audit.json").write_text(json.dumps(record,indent=2)+"\n")
    metrics = {key:json.loads((results/(key+".json")).read_text()) for key in ("play","web")}
    plot(metrics,args.output/"content/book/5-8/figs")
