"""M4.1 最小 CPU 蒸馏实验：字节级分词器、可配置 TinyGPT、数据打包、训练与评估。"""
from training.tiny_gpt import TinyGPT, TinyGPTConfig, PRESETS, count_parameters  # noqa: F401
from training.tokenizer import ByteTokenizer  # noqa: F401