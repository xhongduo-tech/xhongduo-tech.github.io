"""7.9 授权词表、八张 NVIDIA GPU 上的短训练复测。未在本机运行。
在 torchtitan 429b33b9fac14323c097771dfaa0ab11d246e1b7 根目录放本文件。
NGPU=8 MODULE=torchtitan_book_7_9 CONFIG=book_1b ./run_train.sh
"""
import os
from dataclasses import replace

from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.data.text_datasets import DATASETS
from torchtitan.models.llama3 import build_model_config
from torchtitan.trainer import Trainer
from torchtitan_recipes.models.llama3 import llama3_8b


def book_1b() -> Trainer.Config:
    # 复用这一版已存在的 8B 基线优化器、分块交叉熵和激活重算策略。
    slots = 2048
    c = llama3_8b(seq_len=slots)
    layout = replace(c.parallelism, data_parallel_shard_degree=8)
    model = build_model_config("1B", seq_len=slots, parallelism=layout)
    assert model.vocab_size == c.model.vocab_size == 128256
    loader = GrainDataLoader.Config(
        max_num_documents=32,
        dataset=ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"]),
        shuffle=False,
    )
    schedule = replace(c.optim.lr_scheduler, warmup_steps=5, decay_type="linear",
                       decay_ratio=None, min_lr_factor=0.1)
    return replace(
        c,
        dump_folder=os.environ.get("BOOK_RUN", "./outputs/book79"),
        hf_assets_path="./assets/hf/Llama-3.2-1B",
        model=model,
        parallelism=layout,
        dataloader=loader,
        optim=replace(c.optim, lr_scheduler=schedule),
        training=replace(c.training, steps=40,
                         num_tokens_per_microbatch_per_dp_rank=slots,
                         num_tokens_per_train_step=8*slots,
                         disable_accelerator_graphs=True),
        metrics=replace(c.metrics, log_freq=5, save_for_all_ranks=True),
        debug=replace(c.debug, seed=79),
        profiler=replace(c.profiler, trace=None),
        checkpointer=CheckpointManager.Config(
            interval=20, keep_latest_k=2, last_save_model_only=False
        ),
    )
