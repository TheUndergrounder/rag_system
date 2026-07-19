from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="intfloat/multilingual-e5-base",
    local_dir="./models/multilingual-e5-base",  
    allow_patterns=[  
        "config.json",
        "model.safetensors",   
        "modules.json",
        "sentence_bert_config.json",
        "sentencepiece.bpe.model",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "README.md",          
    ],
    ignore_patterns=[  
        "*.onnx",
        "*.openvino*",
        "*pytorch_model.bin",  
        "*.eval_results/*",
        "1_Pooling/*",
        "onnx/*",
        "openvino/*",
    ],
)