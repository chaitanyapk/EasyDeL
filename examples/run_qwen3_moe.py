import jax
import torch
import numpy as np
from jax import numpy as jnp
import time

from easydel import AutoEasyDeLModelForCausalLM
from transformers import AutoTokenizer
from jax.sharding import Mesh, PartitionSpec

def main():
    # --- Timers ---
    start_total_time = time.time()
    model_load_time = 0
    tokenizer_load_time = 0
    template_application_time = 0
    tokenization_time = 0
    generation_time = 0
    decoding_time = 0

    # Model and tokenizer names
    model_name = "Qwen/Qwen3-30B-A3B"
    #model_name = "Qwen/Qwen2-57B-A14B"

    devices = jax.devices()
    device_map = {d.id: d for d in devices}
    # Sorting devices in the order [0, 1, 3, 2] as requested
    sorted_devices = [device_map[i] for i in [0, 1, 3, 2]]
    print(f"Custom sorted JAX devices: {[d.id for d in sorted_devices]}")
    devices = np.array(sorted_devices)
    mesh = Mesh(devices.reshape(1, 1, 2, 2), axis_names=('fsdp', 'sp', 'tp', 'data_parallel'))

    
    # Ensure you have 4 devices available
    assert jax.device_count() == 4, "This configuration requires 4 TPU devices."

    print(f"Mesh shape: {mesh.shape}")
    print(f"Mesh axis names: {mesh.axis_names}")
    # Load the model
    print(f"Loading model: {model_name}...")
    start_time = time.time()

    # Load the tokenizer
    print(f"Loading tokenizer: {model_name}...")
    start_time = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    end_time = time.time()
    tokenizer_load_time = end_time - start_time
    print("Tokenizer loaded.")

    # Sample prompts
    prompts = [
        "Tell me a story about a brave knight. Make it long and engaging.",
        "What are the main challenges in space exploration?",
        "Write a python function to calculate the factorial of a number.",
        "Summarize the plot of the movie Inception."
    ]
    
    batch_prompts = prompts

    # Create messages for each prompt
    list_of_messages = [
        [
            {"role": "system", "content": "You are a helpful assistant.",},
            {"role": "user", "content": p}
        ]
        for p in batch_prompts
    ]

    # Apply chat template to all messages
    print("Applying chat template...")
    start_time = time.time()
    
    batched_prompts_templated = [
        tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        ) for messages in list_of_messages
    ]
    
    end_time = time.time()
    template_application_time = end_time - start_time
    print("Chat template applied.")

    with mesh:
        # Generate a response
        print("Tokenizing prompts...")
        start_time = time.time()
        inputs = tokenizer(batched_prompts_templated, 
            return_tensors="jax", 
            padding=True, 
            truncation=True, 
            max_length=256 
        )
        input_ids = inputs.input_ids
        end_time = time.time()
        tokenization_time = end_time - start_time
        print("Prompts tokenized.")
        
        # --- Correct the input sharding PartitionSpec ---
        # We shard the batch dimension across the 'data_parallel' axis from your mesh.
        # The sequence dimension is not sharded (None).
        # input_sharding = jax.sharding.NamedSharding(
        #     mesh,
        #     PartitionSpec('data_parallel', None)
        # )

        # # This part of your code remains the same
        # for key in inputs:
        #     inputs[key] = jax.device_put(inputs[key], input_sharding)

        input_sequence_length = input_ids.shape[1]

        model = AutoEasyDeLModelForCausalLM.from_pretrained(
            model_name,
            dtype=jnp.float8_e4m3fn,
            param_dtype=jnp.float8_e4m3fn,
            precision=jax.lax.Precision("fastest"),
            config_kwargs={'use_flash_attention_2': True},
            mesh=mesh
        )
        end_time = time.time()
        model_load_time = end_time - start_time
        print("Model loaded.")
        # Generate text
        print("Generating responses...")
        start_time = time.time()
        output = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=True,
            top_k=50,
            top_p=0.95,
        )
        output.sequences.block_until_ready()
        end_time = time.time()
        generation_time = end_time - start_time
        print("Responses generated.")

        output_sequence_length = output.sequences.shape[1]
        num_output_tokens_per_sample = output_sequence_length - input_sequence_length
        total_output_tokens = num_output_tokens_per_sample * output.sequences.shape[0]

        # Decode and print the response
        print("Decoding responses...")
        start_time = time.time()
        responses = tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
        end_time = time.time()
        decoding_time = end_time - start_time
        print("Responses decoded.")
    
    end_total_time = time.time()
    total_time = end_total_time - start_total_time

    # --- Performance Metrics ---
    print("--- Performance Metrics ---")
    print(f"Total execution time: {total_time:.2f}s")
    print(f"Model loading time: {model_load_time:.2f}s")
    print(f"Tokenizer loading time: {tokenizer_load_time:.2f}s")
    print(f"Template application time: {template_application_time:.4f}s")
    print(f"Tokenization time: {tokenization_time:.4f}s")
    print(f"Generation time: {generation_time:.2f}s")
    print(f"Decoding time: {decoding_time:.4f}s")
    
    print("--- Token Information ---")
    print(f"Input sequence length: {input_sequence_length}")
    print(f"Number of input tokens per sample: {input_sequence_length}")
    print(f"Total number of input tokens: {input_ids.size}")
    print(f"Number of output tokens per sample: {num_output_tokens_per_sample}")
    print(f"Total number of output tokens: {total_output_tokens}")

    print("--- Sample Responses ---")
    for i in range(4):
        print(f"--- Response for prompt {i+1} ---")
        print(responses[i])
        print("-" * (len(f"--- Response for prompt {i+1} ---")))


if __name__ == "__main__":
    main()
