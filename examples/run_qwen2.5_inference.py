import jax
import numpy as np
from jax import numpy as jnp
from jax.experimental import mesh_utils
from jax.sharding import Mesh
import time
import logging
import os
import sys

from easydel import AutoEasyDeLModelForCausalLM
from transformers import AutoTokenizer


def main():
    log_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qwen2_times.log')

    # Set up logging to both file and console
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    # Remove existing handlers
    if logger.handlers:
        for handler in logger.handlers:
            logger.removeHandler(handler)

    # Create file handler
    file_handler = logging.FileHandler(log_file_path, mode='w')
    file_handler.setLevel(logging.INFO)

    # Create console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    # Create formatter and add it to the handlers
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # Add the handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Step 1: Device and Mesh creation
    start_time = time.time()
    logging.info("Creating device mesh...")
    devices = jax.devices()
    device_type = devices[0].platform
    logging.info(f"Using device: {device_type}")

    # This creates a 2D mesh of shape (1, num_devices), which is required for ("dp", "mp") axis names.
    device_mesh = mesh_utils.create_device_mesh((1, len(devices)))
    mesh = Mesh(device_mesh, ("dp", "mp"))  # Name the axes for data and model parallelism
    logging.info("Device mesh created.")
    end_time = time.time()
    logging.info(f"Device and Mesh creation took {end_time - start_time:.2f} seconds.")

    # Model and tokenizer names - CORRECTED
    model_name = "Qwen/Qwen2-7B-Instruct"

    # Define sharding configuration
    # This tells EasyDeL how to split the model.
    # It splits the model's hidden layers across the 'mp' axis of your mesh.
    sharding_config = {
        "sharding_axis_dims": (1, -1, 1, 1, 1),  # A common config for FSDP-style sharding
        "sharding_axis_names": ("dp", "mp", "fsdp", "tp", "sp")  # Maps to the mesh axes
    }

    with mesh:
        # Step 2: Load the model
        start_time = time.time()
        logging.info(f"Loading and sharding model: {model_name}...")
        # Use bfloat16 for memory efficiency
        model = AutoEasyDeLModelForCausalLM.from_pretrained(
            model_name,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            precision=jax.lax.Precision("fastest"),
            # PASS THE SHARDING ARGUMENTS HERE
            sharding_axis_dims=sharding_config["sharding_axis_dims"],
            sharding_axis_names=sharding_config["sharding_axis_names"],
        )
        logging.info("Model loaded and sharded.")
        end_time = time.time()
        logging.info(f"Model loading and sharding took {end_time - start_time:.2f} seconds.")

        # Step 3: Load the tokenizer
        start_time = time.time()
        logging.info(f"Loading tokenizer: {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Set a padding token if it's not already set
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        logging.info("Tokenizer loaded.")
        end_time = time.time()
        logging.info(f"Tokenizer loading took {end_time - start_time:.2f} seconds.")

        # Create a batch of 16 prompts
        prompts = [
            "Tell me a story about a brave knight.",
            "What is the capital of France?",
            "Write a python function to calculate fibonacci series.",
            "Explain the theory of relativity in simple terms."
        ] * 1  # Replicate 4 times to get 16 prompts

        prompts = ["Write a python function to calculate fibonacci series."]

        messages_batch = [
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": p},
            ] for p in prompts
        ]

        text_batch = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in messages_batch]


        # Step 4: Tokenize prompt
        start_time = time.time()
        logging.info("Tokenizing prompt...")
        inputs = tokenizer(text_batch, return_tensors="jax", padding=True)
        logging.info("Prompt tokenized.")
        end_time = time.time()
        logging.info(f"Tokenizing prompt took {end_time - start_time:.2f} seconds.")

        # Step 5: Generate text
        start_time = time.time()
        num_prompts = len(prompts)
        logging.info(f"Generating responses for a batch of {num_prompts} prompts...")
        output = model.generate(**inputs, max_new_tokens=128, do_sample=True, top_k=50, top_p=0.95)
        logging.info("Responses generated.")
        end_time = time.time()
        generation_time = end_time - start_time
        throughput = num_prompts / generation_time
        logging.info(f"Generation took {generation_time:.2f} seconds for {num_prompts} prompts.")
        logging.info(f"Throughput: {throughput:.2f} prompts/second.")


        # Step 6: Decode response
        start_time = time.time()
        logging.info("Decoding responses...")
        responses = tokenizer.batch_decode(output.sequences, skip_special_tokens=True)
        logging.info("Responses decoded.")
        end_time = time.time()
        logging.info(f"Decoding took {end_time - start_time:.2f} seconds.")

        logging.info("--- Generated Responses ---")
        for i, response in enumerate(responses):
            logging.info(f"Response {i+1}:\n{response}\n---")

if __name__ == "__main__":
    main()