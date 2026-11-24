"""Publish training receipts for all three fixed upstream SFT seeds.

Run this script with the completed training run directory. It reopens the six
files of each final adapter (protocol, result, resources, steps, config and
weights), verifies the independent upstream freeze, checks the full unit suite
receipt, then writes compact reproducibility evidence to reports/native_sft_seeds_v1.
"""
import argparse
import gzip
import json
import shutil
from pathlib import Path

from mirrorframe.io import sha256
from run_native_sft_seeds import ROOT, SEEDS, audit, read, save


def publish(run):
    import torch
    torch.set_num_threads(2)
    state, freeze = read(run/"status.json"), read(run/"freeze.json")
    assert state["status"] == "complete" and state["stage"] == "three_upstream_adapters"
    assert freeze["seeds"] == list(SEEDS) and freeze["binding"] == sha256(run/"binding.json")
    assert set(i["seed"] for i in freeze["adapters"]) == set(SEEDS)
    suite = (run/"final_unittest.log").read_text()
    assert suite.rstrip().endswith("OK") and "Ran " in suite
    count = int(suite.rsplit("Ran ", 1)[1].split(" tests", 1)[0])
    out = ROOT/"reports/native_sft_seeds_v1"
    out.mkdir(exist_ok=True)
    for seed, item in zip(SEEDS, freeze["adapters"], strict=True):
        stage = run/str(seed)
        check = audit(stage, seed, False)
        assert check == item == read(run/(str(seed)+"_audit.json"))
        dst = out/str(seed)
        dst.mkdir(exist_ok=True)
        for name in ("protocol.json","result.json","resource.json"):
            shutil.copyfile(stage/name, dst/name)
        (dst/"steps.jsonl.gz").write_bytes(gzip.compress((stage/"steps.jsonl").read_bytes(),mtime=0))
    assert len({a["sha256"] for a in freeze["adapters"]}) == 3
    for name in ("binding.json","freeze.json","smoke_audit.json"):
        shutil.copyfile(run/name,out/name)
    rows=["| 训练种子 | 样本 | 更新 | 占卡分钟 | 峰值分配 GiB | 权重 SHA-256 前缀 |",
          "|---|---:|---:|---:|---:|---|"]
    for d in freeze["adapters"]:
        rows.append(f'| {d["seed"]} | {d["samples"]} | {d["steps"]} | {d["worker_wall_seconds"]/60:.1f} | {d["torch_peak_allocated_bytes"]/2**30:.2f} | {d["sha256"][:12]} |')
    content = ["# 三种子独立上游原图 SFT", "",
               "供下游为各自种子装载独立的语言 LoRA，并核对原图原题训练数据、步数和成本。", "",
               *rows, "",
               "每个种子都从同一冻结的 Qwen3.5-4B 权重初始化。每步为最多 8 条原题的 assistant 答案及结束标记计算损失，末批保留。种子同时控制 LoRA 初始化和原题顺序。每个正式适配器独立核验配置、全部 56 对 A/B 张量与实际权重、训练日志和输入序列。模型训练日志中的 worker 时间含加载与保存。", "",
               f'总计 {sum(a["worker_wall_seconds"] for a in freeze["adapters"])/3600:.2f} 正式 GPU 小时。8 题 smoke 另计，完整测试通过 {count} 项。', "",
               "本次训练没有模型质量评价结果。下一阶段按各个种子分别计算原图及工具视图的输出，再建立同种子的 Agent、RL 和同输入监督对照。", "",
               "[冻结三组权重、成本及 NAS 位置](freeze.json) · [基础权重与数据绑定](binding.json) · [烟测记录](smoke_audit.json) · [验收与测试资源](audit.json)。各个种子子目录保存协议、逐步训练压缩记录和资源回执。"]
    (out/"README.md").write_text("\n".join(content)+"\n")
    save(out/"audit.json",dict(run=str(run),full_suite=count,full_suite_sha256=sha256(run/"final_unittest.log"),
         freeze_sha256=sha256(run/"freeze.json"),raw_steps_sha256={str(a["seed"]):a["steps_sha256"] for a in freeze["adapters"]}))
    return count


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    print(publish(parser.parse_args().run.resolve()))
