import jax
import torch
import numpy as np
from jax import numpy as jnp
from jax.sharding import Mesh
from jax.experimental import mesh_utils

from easydel import AutoEasyDeLModelForCausalLM
from transformers import AutoTokenizer


def main():
    # Create a device mesh
    print("Creating device mesh...")
    devices = jax.devices()
    mesh = Mesh(mesh_utils.create_device_mesh((len(devices),)), devices)
    print("Device mesh created.")

    with mesh:
        # Model and tokenizer names
        model_name = "Qwen/Qwen3-30B-A3B"

        # Load the model
        print(f"Loading model: {model_name}...")
        model = AutoEasyDeLModelForCausalLM.from_pretrained(
            model_name,
            dtype=jnp.bfloat16,
            param_dtype=jnp.bfloat16,
            precision=jax.lax.Precision("fastest"),
        )
        print("Model loaded.")

        # Load the tokenizer
        print(f"Loading tokenizer: {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        print("Tokenizer loaded.")

        # Sample prompt
        prompt = "Tell me a story about a brave knight. Make it long and engaging."
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]
        
        # Apply chat template
        print("Applying chat template...")
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        print("Chat template applied.")

        # Generate a response
        print("Tokenizing prompt...")
        inputs = tokenizer(prompt, return_tensors="jax")
        print("Prompt tokenized.")
        
        # Generate text
        print("Generating response...")
        output = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            top_k=50,
            top_p=0.95
        )
        print("Response generated.")

        # Decode and print the response
        print("Decoding response...")
        output_ids = np.array(output[0])
        print(output_ids)
        response = tokenizer.decode(output_ids.tolist()[0], skip_special_tokens=True)   
        print("Response decoded.")
        print(f"Generated response:\n{response}")


if __name__ == "__main__":
    main()