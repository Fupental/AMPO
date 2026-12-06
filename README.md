# AMPO: Agent Memory Utilization via Policy Optimization

Official core implementation of **AMPO: Agent Memory Utilization via Policy Optimization** (AAAI 2027).

Zhihang Fu\*, Gu Tang\*, Wenxuan Zhou, Sun Fanxvn, Xiaoying Gan†, Luoyi Fu  
Shanghai Jiao Tong University; Harbin Institute of Technology  
(\*Equal contribution. †Corresponding author.)

## Structure

```text
AMPO/
├── ampo/
│   ├── model/selector.py        # Multiway-attention Transformer selector
│   ├── retrieval/candidates.py  # Candidate pool recall
│   ├── retrieval/embeddings.py  # Dense text embedder
│   ├── scoring/choice.py        # Frozen LLM scorer
│   └── data/math.py             # Memory loader and prompt formatter
├── sft/
│   ├── build_supervision.py     # Offline beam search supervision
│   └── train_sft.py             # Score-Weighted SFT
├── grpo/
│   └── train_grpo.py            # GRPO with paired downstream rewards
└── requirements.txt
```

## Installation

```bash
pip install -r requirements.txt
```

## Citation

```bibtex
@inproceedings{fu2027ampo,
  title     = {AMPO: Agent Memory Utilization via Policy Optimization},
  author    = {Fu, Zhihang and Tang, Gu and Zhou, Wenxuan and Sun, Fanxvn and Gan, Xiaoying and Fu, Luoyi},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI)},
  year      = {2027}
}
```

## License

MIT License. See [LICENSE](LICENSE).
