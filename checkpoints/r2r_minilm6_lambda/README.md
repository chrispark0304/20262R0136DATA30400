---
tags:
- sentence-transformers
- cross-encoder
- reranker
- generated_from_trainer
- dataset_size:90000
- loss:LambdaLoss
base_model: cross-encoder/ms-marco-MiniLM-L6-v2
pipeline_tag: text-ranking
library_name: sentence-transformers
---

# CrossEncoder based on cross-encoder/ms-marco-MiniLM-L6-v2

This is a [Cross Encoder](https://www.sbert.net/docs/cross_encoder/usage/usage.html) model finetuned from [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) using the [sentence-transformers](https://www.SBERT.net) library. It computes scores for pairs of texts, which can be used for text reranking and semantic search.

## Model Details

### Model Description
- **Model Type:** Cross Encoder
- **Base model:** [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) <!-- at revision 233902d25c440f23af6f7d6e94d2946bac0bee0a -->
- **Maximum Sequence Length:** 512 tokens
- **Number of Output Labels:** 1 label
- **Supported Modality:** Text
<!-- - **Training Dataset:** Unknown -->
<!-- - **Language:** Unknown -->
<!-- - **License:** Unknown -->

### Model Sources

- **Documentation:** [Sentence Transformers Documentation](https://sbert.net)
- **Documentation:** [Cross Encoder Documentation](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- **Repository:** [Sentence Transformers on GitHub](https://github.com/huggingface/sentence-transformers)
- **Hugging Face:** [Cross Encoders on Hugging Face](https://huggingface.co/models?library=sentence-transformers&other=cross-encoder)

### Full Model Architecture

```
CrossEncoder(
  (0): Transformer({'transformer_task': 'sequence-classification', 'modality_config': {'text': {'method': 'forward', 'method_output_name': 'logits'}}, 'module_output_name': 'scores', 'architecture': 'BertForSequenceClassification'})
)
```

## Usage

### Direct Usage (Sentence Transformers)

First install the Sentence Transformers library:

```bash
pip install -U sentence-transformers
```

Then you can load this model and run inference.
```python
from sentence_transformers import CrossEncoder

# Download from the 🤗 Hub
model = CrossEncoder("cross_encoder_model_id")
# Get scores for pairs of inputs
pairs = [
    ['COMFORTABLE AND ATTRACTIVE MY DAD HAD TO REDRILL ALL THE HOLES IN ORDER TO ASSEMBLE THESE CHAIRS BUT ASIDE FROM THAT THEY ARE GREAT', 'YES,YES,YES!!!!!! My chairs go great with my European cafe curtains i had,previously ordered!!!!Beautiful combination.'],
    ['COMFORTABLE AND ATTRACTIVE MY DAD HAD TO REDRILL ALL THE HOLES IN ORDER TO ASSEMBLE THESE CHAIRS BUT ASIDE FROM THAT THEY ARE GREAT', 'Beautiful Solid Wood Stools - with one slight flaw These stools are beautiful and easy for my wife and I to assemble. The only thing I would suggest to the manufacturer would be to add brass foot rest protects to the bottom rung of the stool. My concern is that over time the wood rung will get worn out from people putting their feet on them. Other than that, these are solid and easy to assemble.'],
    ['COMFORTABLE AND ATTRACTIVE MY DAD HAD TO REDRILL ALL THE HOLES IN ORDER TO ASSEMBLE THESE CHAIRS BUT ASIDE FROM THAT THEY ARE GREAT', 'Broken rung One of the rungs broke with very minimal pressure, turns out there was a rotten area on the inside of the rung which couldn’t be seen due to paint. Low quality wood used I hope nothing else breaks. Other than that they are as described.'],
    ['COMFORTABLE AND ATTRACTIVE MY DAD HAD TO REDRILL ALL THE HOLES IN ORDER TO ASSEMBLE THESE CHAIRS BUT ASIDE FROM THAT THEY ARE GREAT', 'Great chairs It was easy to put together. We enjoy eating our meals at the counter now. Very comfy and good looking. Many complements!'],
]
scores = model.predict(pairs)
print(scores)
# [-6.5742 -6.7461 -6.7734 -6.582 ]

# Or rank different texts based on similarity to a single text
ranks = model.rank(
    'COMFORTABLE AND ATTRACTIVE MY DAD HAD TO REDRILL ALL THE HOLES IN ORDER TO ASSEMBLE THESE CHAIRS BUT ASIDE FROM THAT THEY ARE GREAT',
    [
        'YES,YES,YES!!!!!! My chairs go great with my European cafe curtains i had,previously ordered!!!!Beautiful combination.',
        'Beautiful Solid Wood Stools - with one slight flaw These stools are beautiful and easy for my wife and I to assemble. The only thing I would suggest to the manufacturer would be to add brass foot rest protects to the bottom rung of the stool. My concern is that over time the wood rung will get worn out from people putting their feet on them. Other than that, these are solid and easy to assemble.',
        'Broken rung One of the rungs broke with very minimal pressure, turns out there was a rotten area on the inside of the rung which couldn’t be seen due to paint. Low quality wood used I hope nothing else breaks. Other than that they are as described.',
        'Great chairs It was easy to put together. We enjoy eating our meals at the counter now. Very comfy and good looking. Many complements!',
    ]
)
# [{'corpus_id': ..., 'score': ...}, {'corpus_id': ..., 'score': ...}, ...]
```

<!--
### Direct Usage (Transformers)

<details><summary>Click to see the direct usage in Transformers</summary>

</details>
-->

<!--
### Downstream Usage (Sentence Transformers)

You can finetune this model on your own dataset.

<details><summary>Click to expand</summary>

</details>
-->

<!--
### Out-of-Scope Use

*List how the model may foreseeably be misused and address what users ought not to do with the model.*
-->

<!--
## Bias, Risks and Limitations

*What are the known or foreseeable issues stemming from this model? You could also flag here known failure cases or weaknesses of the model.*
-->

<!--
### Recommendations

*What are recommendations with respect to the foreseeable issues? For example, filtering explicit content.*
-->

## Training Details

### Training Dataset

#### Unnamed Dataset

* Size: 90,000 training samples
* Columns: <code>query</code>, <code>docs</code>, and <code>labels</code>
* Approximate statistics based on the first 100 samples:
  |          | query                                                                                | docs                               | labels                             |
  |:---------|:-------------------------------------------------------------------------------------|:-----------------------------------|:-----------------------------------|
  | type     | string                                                                               | list                               | list                               |
  | modality | text                                                                                 |                                    |                                    |
  | details  | <ul><li>min: 11 tokens</li><li>mean: 102.21 tokens</li><li>max: 512 tokens</li></ul> | <ul><li>size: 4 elements</li></ul> | <ul><li>size: 4 elements</li></ul> |
* Samples:
  | query                                                                                                                                               | docs                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          | labels                            |
  |:----------------------------------------------------------------------------------------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:----------------------------------|
  | <code>COMFORTABLE AND ATTRACTIVE MY DAD HAD TO REDRILL ALL THE HOLES IN ORDER TO ASSEMBLE THESE CHAIRS BUT ASIDE FROM THAT THEY ARE GREAT</code>    | <code>['YES,YES,YES!!!!!! My chairs go great with my European cafe curtains i had,previously ordered!!!!Beautiful combination.', 'Beautiful Solid Wood Stools - with one slight flaw These stools are beautiful and easy for my wife and I to assemble. The only thing I would suggest to the manufacturer would be to add brass foot rest protects to the bottom rung of the stool. My concern is that over time the wood rung will get worn out from people putting their feet on them. Other than that, these are solid and easy to assemble.', 'Broken rung One of the rungs broke with very minimal pressure, turns out there was a rotten area on the inside of the rung which couldn’t be seen due to paint. Low quality wood used I hope nothing else breaks. Other than that they are as described.', 'Great chairs It was easy to put together. We enjoy eating our meals at the counter now. Very comfy and good looking. Many complements!']</code>               | <code>[0.0, 0.0, 0.0, 1.0]</code> |
  | <code>Five Stars I have been very pleased with these stools. I weigh 220 lbs and no problems holding me up :)</code>                                | <code>['Tight Holes for top screws super tight have bruises on my hands from cranking and holding pins so they don’t spin. Overall the idea of the build was common sense.', "looks awesome but impossible to sit on! I saw this product online and it looked awesome. It looks just as good in real life. Bad news now - it's impossible to sit on this without sliding off(unless you wear wet leather pants always - which I don't ). I will try to post a video so you can easily see what I mean. If someone knows a way to make this usable pls let me know else I will be returning this next week for a full refund.", 'Not sturdy These look more sturdy than they are. I don’t care for them at all. They were easy to assemble and I wanted something without a back but I’ll be going back with bigger chairs.', 'Great chairs It was easy to put together. We enjoy eating our meals at the counter now. Very comfy and good looking. Many complements!']</code> | <code>[0.0, 0.0, 0.0, 1.0]</code> |
  | <code>Great chairs It was easy to put together. We enjoy eating our meals at the counter now. Very comfy and good looking. Many complements!</code> | <code>['one was dented and messed up Great deal but 1 came with dents and marks all over it, the others seem to be ok.', 'Holes do not line up I like these stools and the look of them. However, assembly is challenging because none of the holes line up. In trying to live up one of the legs and screwing in the screw the wood split. A lot more quality control should be done in the production of these stools.', 'Sturdy and Perfect I put these stools together today and they are perfect in my kitchen. They are sturdy and easy to assemble.', 'Cheaply Constructed Barstools Parts were chipped. Poor instructions. Did not fit properly. Take this off the market, please.C']</code>                                                                                                                                                                                                                                                                          | <code>[0.0, 1.0, 0.0, 0.0]</code> |
* Loss: [<code>LambdaLoss</code>](https://sbert.net/docs/package_reference/cross_encoder/losses.html#lambdaloss) with these parameters:
  ```json
  {
      "weighting_scheme": "sentence_transformers.cross_encoder.losses.lambda_loss.NDCGLoss2PPScheme",
      "k": null,
      "sigma": 1.0,
      "eps": 1e-10,
      "reduction_log": "binary",
      "activation_fn": "torch.nn.modules.linear.Identity",
      "mini_batch_size": null
  }
  ```

### Training Hyperparameters
#### Non-Default Hyperparameters

- `per_device_train_batch_size`: 16
- `learning_rate`: 2e-05
- `num_train_epochs`: 1
- `warmup_ratio`: 0.1
- `fp16`: True

#### All Hyperparameters
<details><summary>Click to expand</summary>

- `overwrite_output_dir`: False
- `do_predict`: False
- `prediction_loss_only`: True
- `per_device_train_batch_size`: 16
- `per_device_eval_batch_size`: 8
- `per_gpu_train_batch_size`: None
- `per_gpu_eval_batch_size`: None
- `gradient_accumulation_steps`: 1
- `eval_accumulation_steps`: None
- `torch_empty_cache_steps`: None
- `learning_rate`: 2e-05
- `weight_decay`: 0.0
- `adam_beta1`: 0.9
- `adam_beta2`: 0.999
- `adam_epsilon`: 1e-08
- `max_grad_norm`: 1.0
- `num_train_epochs`: 1
- `max_steps`: -1
- `lr_scheduler_type`: linear
- `lr_scheduler_kwargs`: None
- `warmup_ratio`: 0.1
- `warmup_steps`: 0
- `log_level`: passive
- `log_level_replica`: warning
- `log_on_each_node`: True
- `logging_nan_inf_filter`: True
- `save_safetensors`: True
- `save_on_each_node`: False
- `save_only_model`: False
- `restore_callback_states_from_checkpoint`: False
- `no_cuda`: False
- `use_cpu`: False
- `use_mps_device`: False
- `seed`: 42
- `data_seed`: None
- `jit_mode_eval`: False
- `bf16`: False
- `fp16`: True
- `fp16_opt_level`: O1
- `half_precision_backend`: auto
- `bf16_full_eval`: False
- `fp16_full_eval`: False
- `tf32`: None
- `local_rank`: 0
- `ddp_backend`: None
- `tpu_num_cores`: None
- `tpu_metrics_debug`: False
- `debug`: []
- `dataloader_drop_last`: False
- `dataloader_num_workers`: 0
- `dataloader_prefetch_factor`: None
- `past_index`: -1
- `disable_tqdm`: False
- `remove_unused_columns`: True
- `label_names`: None
- `load_best_model_at_end`: False
- `ignore_data_skip`: False
- `fsdp`: []
- `fsdp_min_num_params`: 0
- `fsdp_config`: {'min_num_params': 0, 'xla': False, 'xla_fsdp_v2': False, 'xla_fsdp_grad_ckpt': False}
- `fsdp_transformer_layer_cls_to_wrap`: None
- `accelerator_config`: {'split_batches': False, 'dispatch_batches': None, 'even_batches': True, 'use_seedable_sampler': True, 'non_blocking': False, 'gradient_accumulation_kwargs': None}
- `parallelism_config`: None
- `deepspeed`: None
- `label_smoothing_factor`: 0.0
- `optim`: adamw_torch_fused
- `optim_args`: None
- `adafactor`: False
- `group_by_length`: False
- `length_column_name`: length
- `project`: huggingface
- `trackio_space_id`: trackio
- `ddp_find_unused_parameters`: None
- `ddp_bucket_cap_mb`: None
- `ddp_broadcast_buffers`: False
- `dataloader_pin_memory`: True
- `dataloader_persistent_workers`: False
- `skip_memory_metrics`: True
- `use_legacy_prediction_loop`: False
- `push_to_hub`: False
- `resume_from_checkpoint`: None
- `hub_model_id`: None
- `hub_strategy`: every_save
- `hub_private_repo`: None
- `hub_always_push`: False
- `hub_revision`: None
- `gradient_checkpointing`: False
- `gradient_checkpointing_kwargs`: None
- `include_inputs_for_metrics`: False
- `include_for_metrics`: []
- `eval_do_concat_batches`: True
- `fp16_backend`: auto
- `push_to_hub_model_id`: None
- `push_to_hub_organization`: None
- `mp_parameters`: 
- `auto_find_batch_size`: False
- `full_determinism`: False
- `torchdynamo`: None
- `ray_scope`: last
- `ddp_timeout`: 1800
- `torch_compile`: False
- `torch_compile_backend`: None
- `torch_compile_mode`: None
- `include_tokens_per_second`: False
- `include_num_input_tokens_seen`: no
- `neftune_noise_alpha`: None
- `optim_target_modules`: None
- `batch_eval_metrics`: False
- `eval_on_start`: False
- `use_liger_kernel`: False
- `liger_kernel_config`: None
- `eval_use_gather_object`: False
- `average_tokens_across_devices`: True
- `prompts`: None
- `batch_sampler`: batch_sampler
- `multi_dataset_batch_sampler`: proportional
- `router_mapping`: {}
- `learning_rate_mapping`: {}

</details>

### Training Logs
<details><summary>Click to expand</summary>

| Epoch  | Step | Training Loss |
|:------:|:----:|:-------------:|
| 0.0089 | 50   | 3.4542        |
| 0.0178 | 100  | 3.1627        |
| 0.0267 | 150  | 2.8871        |
| 0.0356 | 200  | 2.6208        |
| 0.0444 | 250  | 2.519         |
| 0.0533 | 300  | 2.5892        |
| 0.0622 | 350  | 2.4772        |
| 0.0711 | 400  | 2.5957        |
| 0.08   | 450  | 2.5141        |
| 0.0889 | 500  | 2.43          |
| 0.0978 | 550  | 2.4454        |
| 0.1067 | 600  | 2.5427        |
| 0.1156 | 650  | 2.5234        |
| 0.1244 | 700  | 2.492         |
| 0.1333 | 750  | 2.5005        |
| 0.1422 | 800  | 2.3992        |
| 0.1511 | 850  | 2.4442        |
| 0.16   | 900  | 2.4217        |
| 0.1689 | 950  | 2.357         |
| 0.1778 | 1000 | 2.4095        |
| 0.1867 | 1050 | 2.4798        |
| 0.1956 | 1100 | 2.4532        |
| 0.2044 | 1150 | 2.3564        |
| 0.2133 | 1200 | 2.4795        |
| 0.2222 | 1250 | 2.459         |
| 0.2311 | 1300 | 2.4215        |
| 0.24   | 1350 | 2.3841        |
| 0.2489 | 1400 | 2.3621        |
| 0.2578 | 1450 | 2.4482        |
| 0.2667 | 1500 | 2.3838        |
| 0.2756 | 1550 | 2.4349        |
| 0.2844 | 1600 | 2.4536        |
| 0.2933 | 1650 | 2.4261        |
| 0.3022 | 1700 | 2.4756        |
| 0.3111 | 1750 | 2.4206        |
| 0.32   | 1800 | 2.4187        |
| 0.3289 | 1850 | 2.3445        |
| 0.3378 | 1900 | 2.4573        |
| 0.3467 | 1950 | 2.3483        |
| 0.3556 | 2000 | 2.3967        |
| 0.3644 | 2050 | 2.4174        |
| 0.3733 | 2100 | 2.4713        |
| 0.3822 | 2150 | 2.2951        |
| 0.3911 | 2200 | 2.3513        |
| 0.4    | 2250 | 2.3566        |
| 0.4089 | 2300 | 2.4174        |
| 0.4178 | 2350 | 2.4201        |
| 0.4267 | 2400 | 2.4048        |
| 0.4356 | 2450 | 2.3837        |
| 0.4444 | 2500 | 2.3444        |
| 0.4533 | 2550 | 2.427         |
| 0.4622 | 2600 | 2.4239        |
| 0.4711 | 2650 | 2.3727        |
| 0.48   | 2700 | 2.3902        |
| 0.4889 | 2750 | 2.3437        |
| 0.4978 | 2800 | 2.3703        |
| 0.5067 | 2850 | 2.4792        |
| 0.5156 | 2900 | 2.4024        |
| 0.5244 | 2950 | 2.3808        |
| 0.5333 | 3000 | 2.3925        |
| 0.5422 | 3050 | 2.4229        |
| 0.5511 | 3100 | 2.3086        |
| 0.56   | 3150 | 2.3807        |
| 0.5689 | 3200 | 2.3569        |
| 0.5778 | 3250 | 2.3298        |
| 0.5867 | 3300 | 2.3482        |
| 0.5956 | 3350 | 2.3342        |
| 0.6044 | 3400 | 2.2967        |
| 0.6133 | 3450 | 2.4329        |
| 0.6222 | 3500 | 2.3756        |
| 0.6311 | 3550 | 2.4243        |
| 0.64   | 3600 | 2.3959        |
| 0.6489 | 3650 | 2.3833        |
| 0.6578 | 3700 | 2.3572        |
| 0.6667 | 3750 | 2.3843        |
| 0.6756 | 3800 | 2.3542        |
| 0.6844 | 3850 | 2.4141        |
| 0.6933 | 3900 | 2.3408        |
| 0.7022 | 3950 | 2.4119        |
| 0.7111 | 4000 | 2.3079        |
| 0.72   | 4050 | 2.3529        |
| 0.7289 | 4100 | 2.3183        |
| 0.7378 | 4150 | 2.3613        |
| 0.7467 | 4200 | 2.3639        |
| 0.7556 | 4250 | 2.4069        |
| 0.7644 | 4300 | 2.3304        |
| 0.7733 | 4350 | 2.3428        |
| 0.7822 | 4400 | 2.4242        |
| 0.7911 | 4450 | 2.366         |
| 0.8    | 4500 | 2.3615        |
| 0.8089 | 4550 | 2.3425        |
| 0.8178 | 4600 | 2.3803        |
| 0.8267 | 4650 | 2.3622        |
| 0.8356 | 4700 | 2.3288        |
| 0.8444 | 4750 | 2.3331        |
| 0.8533 | 4800 | 2.3825        |
| 0.8622 | 4850 | 2.3315        |
| 0.8711 | 4900 | 2.3564        |
| 0.88   | 4950 | 2.3409        |
| 0.8889 | 5000 | 2.4186        |
| 0.8978 | 5050 | 2.3934        |
| 0.9067 | 5100 | 2.3817        |
| 0.9156 | 5150 | 2.3405        |
| 0.9244 | 5200 | 2.3877        |
| 0.9333 | 5250 | 2.3434        |
| 0.9422 | 5300 | 2.2611        |
| 0.9511 | 5350 | 2.3721        |
| 0.96   | 5400 | 2.3069        |
| 0.9689 | 5450 | 2.3704        |
| 0.9778 | 5500 | 2.3559        |
| 0.9867 | 5550 | 2.3207        |
| 0.9956 | 5600 | 2.3234        |

</details>

### Training Time
- **Training**: 16.4 minutes

### Framework Versions
- Python: 3.13.16
- Sentence Transformers: 5.7.0
- Transformers: 4.57.6
- PyTorch: 2.14.1+cu130
- Accelerate: 1.15.0
- Datasets: 5.0.1
- Tokenizers: 0.22.2

## Additional Resources

- [Training and Finetuning Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-reranker): the end-to-end guide for training or finetuning Cross Encoder (reranker) models.
- [Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/multimodal-sentence-transformers): use text, image, audio, and video reranker models through the same API.
- [Training and Finetuning Multimodal Embedding & Reranker Models with Sentence Transformers](https://huggingface.co/blog/train-multimodal-sentence-transformers): training multimodal Cross Encoders.

## Citation

### BibTeX

#### Sentence Transformers
```bibtex
@inproceedings{reimers-2019-sentence-bert,
    title = "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks",
    author = "Reimers, Nils and Gurevych, Iryna",
    booktitle = "Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing",
    month = "11",
    year = "2019",
    publisher = "Association for Computational Linguistics",
    url = "https://arxiv.org/abs/1908.10084",
}
```

#### LambdaLoss
```bibtex
@inproceedings{wang2018lambdaloss,
  title={The LambdaLoss Framework for Ranking Metric Optimization},
  author={Wang, Xuanhui and Li, Cheng and Golbandi, Nadav and Bendersky, Michael and Najork, Marc},
  booktitle={Proceedings of the 27th ACM international conference on information and knowledge management},
  pages={1313--1322},
  year={2018}
}
```

<!--
## Glossary

*Clearly define terms in order to be accessible across audiences.*
-->

<!--
## Model Card Authors

*Lists the people who create the model card, providing recognition and accountability for the detailed work that goes into its construction.*
-->

<!--
## Model Card Contact

*Provides a way for people who have updates to the Model Card, suggestions, or questions, to contact the Model Card authors.*
-->