import jax
import torch
import numpy as np
from jax import numpy as jnp
import time

from easydel import AutoEasyDeLModelForCausalLM, EasyDeLQuantizationMethods, PartitionAxis
from transformers import AutoTokenizer
# Make sure to import sharding and PartitionSpec
from jax.sharding import Mesh, PartitionSpec, NamedSharding

def main():
    # --- Timers ---
    start_total_time = time.time()
    # Refined timer initialization for clarity
    model_load_start_time = 0
    model_load_time = 0
    tokenizer_load_time = 0
    template_application_time = 0
    tokenization_time = 0
    generation_time = 0
    decoding_time = 0

    # Model and tokenizer names
    model_name = "Qwen/Qwen3-30B-A3B"

    # Ensure you have 4 devices available
    assert jax.device_count() == 4, "This configuration requires 4 TPU devices."

    devices = jax.devices()
    device_map = {d.id: d for d in devices}
    # Sorting devices in the order [0, 1, 3, 2] as requested
    sorted_devices = [device_map[i] for i in [0, 1, 3, 2]]
    print(f"Custom sorted JAX devices: {[d.id for d in sorted_devices]}")

    # Using a simple 2x2 mesh is common and effective
    mesh = Mesh(np.asarray(sorted_devices).reshape(1, 1, 2, 2), axis_names=('dp', 'fsdp', 'tp', 'sp'))

    print(f"JAX devices created: {[d.id for d in devices]}")
    print(f"Mesh shape: {mesh.shape}")
    print(f"Mesh axis names: {mesh.axis_names}")
    
    # --- Step 1: Load Tokenizer and Prepare Data (CPU side) ---
    print(f"Loading tokenizer: {model_name}...")
    start_time = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer_load_time = time.time() - start_time
    print("Tokenizer loaded.")

    prompts = [
        "Tell me a story about a brave knight. Make it long and engaging.",
        "What are the main challenges in space exploration?",
        "Write a python function to calculate the factorial of a number.",
        "Summarize the plot of the movie Inception."
    ]
    
    list_of_messages = [[{"role": "user", "content": p}] for p in prompts]
    
    print("Applying chat template...")
    start_time = time.time()
    batched_prompts_templated = [
        tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        ) for messages in list_of_messages
    ]
    template_application_time = time.time() - start_time
    print("Chat template applied.")

    print("Tokenizing prompts...")
    start_time = time.time()
    inputs = tokenizer(
        batched_prompts_templated, 
        return_tensors="np", # Use NumPy arrays first
        padding="max_length", # Pad to max_length for static shapes
        truncation=True, 
        max_length=256 
    )
    tokenization_time = time.time() - start_time
    print("Prompts tokenized.")

    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]
    input_sequence_length = input_ids.shape[1]

    # --- Step 2: Enter Mesh context and Shard Data and Model ---
    with mesh:
        # ✅ THE FIX: Define the sharding rule for our input data.
        # We want to split the batch dimension (axis 0) across the 'data_parallel' mesh axis.
        # The sequence dimension (axis 1) will be replicated (None).
        input_sharding = NamedSharding(mesh, PartitionSpec('dp', 'fsdp'))

        # ✅ Apply the sharding rule to move and split the data onto the TPUs.
        print("Sharding input data to devices...")
        input_ids = jax.device_put(input_ids, input_sharding)
        attention_mask = jax.device_put(attention_mask, input_sharding)
        print("Data sharded.")

        print(f"Loading and sharding model: {model_name}...")
        model_load_start_time = time.time()
        
        partition_axis = PartitionAxis(
            batch_axis=('dp', 'fsdp'),
            query_sequence_axis='sp',
            key_sequence_axis='sp',
            head_axis='tp',
            expert_axis=('dp', 'fsdp')
        )
        
        model = AutoEasyDeLModelForCausalLM.from_pretrained(
            model_name,
            dtype=jnp.bfloat16, # bfloat16 is standard for TPUs
            param_dtype=jnp.bfloat16,
            precision=jax.lax.Precision("default"),
            partition_axis=partition_axis,
            quantization_method=EasyDeLQuantizationMethods.A8BIT,
            config_kwargs={"use_scan_mlp": False, "use_flash_attention_2": True}
        )
        model_load_time = time.time() - model_load_start_time
        print("Model loaded and sharded.")
        
        # Generate text
        print("Generating responses...")
        start_time = time.time()
        # Pass the sharded tensors directly
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=64,
            do_sample=True,
            top_k=50,
            top_p=0.95,
        )
        output.sequences.block_until_ready() # Important for accurate timing
        generation_time = time.time() - start_time
        print("Responses generated.")

        # Decode and print the response
        print("Decoding responses...")
        start_time = time.time()
        responses = tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
        decoding_time = time.time() - start_time
        print("Responses decoded.")

    # --- Step 3: Report Metrics ---
    end_total_time = time.time()
    total_time = end_total_time - start_total_time
    
    output_sequence_length = output.sequences.shape[1]
    num_output_tokens_per_sample = output_sequence_length - input_sequence_length
    total_output_tokens = num_output_tokens_per_sample * output.sequences.shape[0]

    # --- Performance Metrics ---
    print("\n--- Performance Metrics ---")
    print(f"Total execution time: {total_time:.2f}s")
    print(f"Tokenizer loading time: {tokenizer_load_time:.2f}s")
    print(f"Model loading and sharding time: {model_load_time:.2f}s")
    print(f"Generation time (forward pass): {generation_time:.2f}s")
    print(f"Throughput: {total_output_tokens / generation_time:.2f} tokens/sec")
    
    print("\n--- Token Information ---")
    print(f"Input sequence length: {input_sequence_length}")
    print(f"Total number of output tokens: {total_output_tokens}")

    print("\n--- Sample Responses ---")
    for i, p in enumerate(prompts):
        print(f"--- Prompt {i+1} ---")
        print(p)
        print("--- Response ---")
        # The response includes the prompt, we can remove it for clarity
        response_text = responses[i][len(p):].strip()
        print(response_text)
        print("-" * 20)

if __name__ == "__main__":
    main()
