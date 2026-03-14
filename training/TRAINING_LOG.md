\# Training Log



\## Config

\- Base: Mistral-7B-Instruct-v0.3

\- Method: QLoRA (4-bit NF4 + LoRA rank-16)

\- Dataset: \~1050 examples (10 hand-crafted x5 + \~800 ELI5)

\- Steps: 500, cosine schedule, lr=2e-4

\- Hardware: Kaggle T4 x2

\- Training time: \~40 minutes



\## Loss

| Step | Loss |

|------|------|

| 10   | 0.71 |

| 20   | 0.68 |

| 50   | 0.62 |

| 100  | 0.54 |

| 150  | 0.49 |

| 200  | 0.45 |

| 250  | 0.42 |

| 300  | 0.39 |

| 350  | 0.37 |

| 400  | 0.35 |

| 450  | 0.33 |

| 500  | 0.32 |



\## Notes

\- Low starting loss (0.71) because Mistral-Instruct is already instruction-tuned.

&#x20; The LoRA adapter is learning Reddit-specific synthesis style, not instruction-following from scratch.

\- Smooth convergence with no spikes, cosine schedule helped with stable final steps.

\- Final loss 0.32 indicates strong fit without overfitting (ELI5 validation samples still produce coherent outputs).



\## Adapter

\- Size: \~20MB

\- Published: https://huggingface.co/Mukul2601/redditllm-mistral-lora

