"""Chat-format GPTQ calibration rows for Qwen3.5-4B: bf16 answers (MLX, sampled, thinking off like the eval) to
prompts that are NOT in eval/greedy_cmp.py PROMPTS, packed into 1024-token rows -> (rows, 1024) int64 .npy for
forge CAL_MIX. Prompts: forge qwen38_calib_gen.PROMPTS (code / agentic / math / explain) + Chinese and general chat.

    python quant/calib_chat.py <hf model dir> <out.npy>
"""
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEQ, MAX_NEW, BATCH = 1024, 640, 8

ZH = [
    "帮我写一段 200 字左右的产品介绍：一款可以离线使用的笔记应用。",
    "我下周要去成都出差三天，帮我列一个行程和要带的东西。",
    "用通俗的话解释一下什么是通货膨胀。",
    "写一首关于秋天的七言绝句，并解释每一句的意思。",
    "我和同事因为项目分工吵架了，应该怎么沟通比较好？",
    "把这段话改得更正式一些：老板，这个事我们搞不定，能不能晚两天交？",
    "给一个初学者讲讲 Python 里的列表和字典有什么区别，配上例子。",
    "写一个 JavaScript 函数，把数组按指定字段分组，并给出用法示例。",
    "用 SQL 查询每个部门工资最高的员工，表结构是 employees(id, name, dept_id, salary)。",
    "一个长方形周长 36 厘米，长比宽多 4 厘米，面积是多少？写出过程。",
    "鸡兔同笼，头 35 个，脚 94 只，鸡和兔各几只？",
    "解释一下 TCP 三次握手，为什么不是两次？",
    "总结一下《西游记》的主要人物和他们的性格特点。",
    "帮我写一封求职信，应聘前端开发工程师，有三年 React 经验。",
    "什么是机器学习里的过拟合？怎么避免？",
    "把下面的英文翻译成中文：The quick adoption of on-device AI is changing how apps handle privacy.",
    "用 Markdown 表格对比一下 iPhone 和安卓手机的优缺点。",
    "请输出一个 JSON，描述一家餐厅：名字、地址、菜系、人均价格和三道招牌菜。",
    "我最近总是失眠，白天很困，有什么办法吗？",
    "解释一下区块链是什么，用一个生活中的比喻。",
    "写一个 Bash 脚本，把当前目录下所有 .jpg 文件按修改日期重命名。",
    "给我出五道小学四年级的数学应用题，并附答案。",
    "介绍一下长城的历史，三段话。",
    "帮我把会议纪要整理成要点：今天讨论了新版本上线时间，定在下月十五号；测试还差两个模块；市场部要提前准备宣传。",
]
EN = [
    "Draft a polite email declining a meeting invitation and proposing two alternative times.",
    "Give me a weekly vegetarian meal plan with a shopping list.",
    "Explain the difference between a process and a thread with an analogy.",
    "Write a short story (about 200 words) about a robot learning to paint.",
    "What are the pros and cons of remote work? Answer as a bulleted list.",
    "Translate into French and Spanish: 'Please remember to turn off the lights when you leave.'",
    "Write a Go HTTP server that serves static files and logs each request.",
    "Write a regular expression that validates IPv4 addresses and explain each part.",
    "Solve: a train leaves at 9:15 at 80 km/h, another at 10:00 at 100 km/h on the same track. When does the second catch up?",
    "Return a YAML config for a GitHub Actions workflow that runs pytest on Python 3.11 and 3.12.",
    "Summarize the causes of World War I in five bullet points.",
    "Explain what a p-value is to someone without a statistics background.",
    "Write a limerick about a cat who loves coffee.",
    "Review this Python code and suggest improvements: def avg(l): s=0\n for i in range(len(l)): s+=l[i]\n return s/len(l)",
    "Explain how HTTPS certificates are validated by a browser.",
    "List ten interview questions for a junior data analyst, with what a good answer covers.",
]


def main(src, out):
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    sys.path.insert(0, str(ROOT / "third_party/anemll-forge/scripts"))
    import ast
    tree = ast.parse((ROOT / "third_party/anemll-forge/scripts/qwen38_calib_gen.py").read_text())
    forge = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "PROMPTS")
    prompts = [p for p, tools in forge if not tools] + ZH + EN
    model, tok = load(src)
    ids = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                   enable_thinking=False) for p in prompts]
    mx.random.seed(0)
    seqs, t0 = [], time.time()
    for b in range(0, len(ids), BATCH):
        r = batch_generate(model, tok, ids[b:b + BATCH], max_tokens=MAX_NEW, return_token_ids=True,
                           sampler=make_sampler(temp=0.7, top_p=0.95, top_k=20))
        end = tok.convert_tokens_to_ids("<|im_end|>")
        for p, g in zip(ids[b:b + BATCH], r.token_ids):
            g = [t for t in g if t not in (end, tok.eos_token_id)]
            seqs.append(list(p) + g + [end, 198])
        print(f"batch {b // BATCH}: {sum(len(s) for s in seqs)} tokens ({time.time() - t0:.0f}s)", flush=True)
    flat = np.concatenate([np.array(s, np.int64) for s in seqs])
    rows = flat[: len(flat) // SEQ * SEQ].reshape(-1, SEQ)
    np.save(out, rows)
    print(f"{len(prompts)} prompts, {len(flat)} tokens -> {rows.shape} -> {out}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
