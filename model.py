import torch 
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)


from peft import LoraConfig,PeftModel
from trl import SFTTrainer
from trl import SFTConfig

import os 

from tqdm import tqdm

torch.cuda.empty_cache()
MODEL_NAME = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

DATASET_ID = "sahil2801/CodeAlpaca-20k"
OUTPUT_DIR = './Tiny-llama-alpaca'

dataset = load_dataset(DATASET_ID , split = "train")

dataset = dataset.shuffle(seed=42).select(range(int(len(dataset) * 0.5)))

quantization_config = BitsAndBytesConfig(
    load_in_4bit= True,
    bnb_4bit_quant_type= "nf4",
)

lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    lora_dropout= 0.05,
    bias = "none",
    task_type= "CAUSAL_LM",
    target_modules= ["q_proj" , "k_proj" , "v_proj" ]
)


attn_implementation="flash_attention_2"
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config = quantization_config,
    device_map = "auto",
    attn_implementation="flash_attention_2"
)

model.config.use_cache = False
model.config.pretraining_tp = 1

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME , trust_remote_code= True)

tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side ="right"


cpu_count = os.cpu_count()
training_args = SFTConfig(
    output_dir = OUTPUT_DIR,
    per_device_train_batch_size = 1,
    gradient_accumulation_steps = 4,
    learning_rate = 2e-4,
    logging_steps =50,
    num_train_epochs  =1 ,
    save_strategy = "epoch",
    bf16 = True,
    dataloader_num_workers= cpu_count -2 ,
    packing = True
)


def formatting_prompts_func(example):
    # Directly access the keys as strings, no loop needed
    if example.get('input'): # Use .get() for safety if 'input' is missing
        text = f"Instruction:\n{example['instruction']}\n\nInput:\n{example['input']}"
    else:
        text = f"Instruction:\n{example['instruction']}"

    # Apply the chat template
    messages = [
        {"role": "user", "content": text},
        {"role": "assistant", "content": example['output']}
    ]
    
    # Return the single formatted string
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

trainer = SFTTrainer (
    model = model ,
    args = training_args,
    train_dataset = dataset,
    peft_config = lora_config,
    processing_class=tokenizer,
    formatting_func = formatting_prompts_func,
)

print("Starting fine tuning")
trainer.train()


#Inference
ADAPTER_PATH = "./Tiny-llama-alpaca/checkpoint-301"

print(f"Loading base model: {MODEL_NAME}")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=quantization_config,
    device_map="auto",
    trust_remote_code=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
print(" Merging adapter weights into the base model for faster inference...")
model = model.merge_and_unload()
model.eval() 


prompt_text = "Write a Python function that finds the nth Fibonacci number."
prompt_text2 = "write a python program that uses linear regression"


messages = [
    {"role": "user", "content": prompt_text2},
]
inputs = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True, # This adds the <|assistant|> token
    return_tensors="pt"
).to(model.device)

print("Generating response...")
# Generate the response
outputs = model.generate(
    inputs,
    max_new_tokens=256,
    do_sample=True,
    temperature=0.7,
    top_k=50,
    top_p=0.95
)


# Decode and print the response, skipping the prompt part
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
# The output will contain the original prompt, so we can clean it up.
# This simple split works well for the TinyLlama chat template.
cleaned_response = response.split("<|assistant|>")[1].strip()

print("---")
print(f"**Prompt:**\n{prompt_text}\n")
print(f"**Generated Response:**\n{cleaned_response}")
print("---")




#calculating perplexity 
NUM_SAMPLES_FOR_EVAL = 500
eval_dataset = dataset.shuffle(seed=42).select(range(NUM_SAMPLES_FOR_EVAL))

full_text = tokenizer.eos_token.join([formatting_prompts_func(sample) for sample in eval_dataset])
print(f"Total text length for evaluation: {len(full_text)} characters")

# --- 3. Calculate Perplexity ---

print("\Calculating perplexity...")
encodings = tokenizer(full_text, return_tensors="pt")
max_length = model.config.max_position_embeddings # e.g., 2048 for TinyLlama
stride = 512 # How many tokens to slide the window by
seq_len = encodings.input_ids.size(1)

nlls = [] # Negative Log-Likelihoods
prev_end_loc = 0

# Use a sliding window to process the text
for begin_loc in tqdm(range(0, seq_len, stride)):
    end_loc = min(begin_loc + max_length, seq_len)
    trg_len = end_loc - prev_end_loc # May be different from stride on last loop
    input_ids = encodings.input_ids[:, begin_loc:end_loc].to(model.device)
    target_ids = input_ids.clone()
    target_ids[:, :-trg_len] = -100 # Ignore loss for overlapping tokens

    with torch.no_grad():
        outputs = model(input_ids, labels=target_ids)
        # The model returns the average NLL for the sequence
        neg_log_likelihood = outputs.loss

    nlls.append(neg_log_likelihood)
    prev_end_loc = end_loc
    if end_loc == seq_len:
        break

# Calculate the final perplexity
perplexity = torch.exp(torch.stack(nlls).mean())

print("\n--- Perplexity Calculation Complete ---")
print(f" Perplexity: {perplexity.item():.4f}")
print("------------------------------------")
