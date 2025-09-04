import easydel as ed
import jax.numpy as jnp
import time
import logging
import os
import sys
import numpy as np
from easydel import AutoEasyDeLModelForCausalLM
from transformers import AutoTokenizer
from easydel.inference.esurge.esurge_engine import RequestOutput

def log_benchmark_metrics(
    all_outputs: list[RequestOutput],
    benchmark_duration: float,
    total_prompts: int,
    logger: logging.Logger
):
    ttfts = [o.metrics['first_token_time'] for o in all_outputs if o.metrics and o.metrics.get('first_token_time') is not None]
    e2els = [o.metrics['processing_time'] for o in all_outputs if o.metrics and o.metrics.get('processing_time') is not None]
    
    tpots = []
    total_input_tokens = 0
    total_generated_tokens = 0

    for o in all_outputs:
        if o.metrics:
            total_input_tokens += o.metrics.get('prompt_tokens', 0)
            generated_tokens = o.metrics.get('generated_tokens', 0)
            total_generated_tokens += generated_tokens
            
            if generated_tokens > 1 and o.metrics.get('first_token_time') is not None:
                processing_time = o.metrics.get('processing_time', 0)
                ttft = o.metrics['first_token_time']
                tpot = (processing_time - ttft) / (generated_tokens - 1)
                tpots.append(tpot)

    logger.info("============ Serving Benchmark Result ============")
    logger.info(f"Successful requests:                     {len(all_outputs)}")
    logger.info(f"Benchmark duration (s):                  {benchmark_duration:.2f}")
    logger.info(f"Total input tokens:                      {total_input_tokens}")
    logger.info(f"Total generated tokens:                  {total_generated_tokens}")
    logger.info(f"Request throughput (req/s):              {total_prompts / benchmark_duration:.2f}")
    logger.info(f"Output token throughput (tok/s):         {total_generated_tokens / benchmark_duration:.2f}")
    logger.info(f"Total Token throughput (tok/s):          {(total_input_tokens + total_generated_tokens) / benchmark_duration:.2f}")
    
    if ttfts:
        logger.info("---------------Time to First Token----------------")
        logger.info(f"Mean TTFT (ms):                          {np.mean(ttfts) * 1000:.2f}")
        logger.info(f"Median TTFT (ms):                        {np.median(ttfts) * 1000:.2f}")
        logger.info(f"P99 TTFT (ms):                           {np.percentile(ttfts, 99) * 1000:.2f}")
    
    if tpots:
        logger.info("-----Time per Output Token (excl. 1st token)------")
        logger.info(f"Mean TPOT (ms):                          {np.mean(tpots) * 1000:.2f}")
        logger.info(f"Median TPOT (ms):                        {np.median(tpots) * 1000:.2f}")
        logger.info(f"P99 TPOT (ms):                           {np.percentile(tpots, 99) * 1000:.2f}")

    if e2els:
        logger.info("----------------End-to-end Latency----------------")
        logger.info(f"Mean E2EL (ms):                          {np.mean(e2els) * 1000:.2f}")
        logger.info(f"Median E2EL (ms):                        {np.median(e2els) * 1000:.2f}")
        logger.info(f"P99 E2EL (ms):                           {np.percentile(e2els, 99) * 1000:.2f}")
    logger.info("==================================================")

def main():
    log_file_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'qwen2_esurge_times.log')

    # Set up logging
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if logger.handlers:
        for handler in logger.handlers:
            logger.removeHandler(handler)
    file_handler = logging.FileHandler(log_file_path, mode='w')
    console_handler = logging.StreamHandler(sys.stdout)
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Initialize eSurge engine with bfloat16 (no quantization)
    # This is the most performant option, but memory-intensive.
    logging.info("Initializing eSurge engine in bfloat16...")
    start_time = time.time()
    
    engine = ed.eSurge(
        model="Qwen/Qwen2.5-14B", 
        dtype=jnp.bfloat16,
        max_model_len=2048,
        max_num_seqs=128, 
    )
    
    end_time = time.time()
    logging.info(f"eSurge engine initialized in {end_time - start_time:.2f} seconds.")

    # Create a batch of 100 prompts
    prompts = [f"What is the {i}th prime number?" for i in range(1, 101)]

    # Define sampling parameters
    sampling_params = ed.SamplingParams(
        max_tokens=128,
        top_k=50,
        top_p=0.95,
        temperature=0.9,
    )

    # Process prompts in batches for robustness
    # With bfloat16, the batch size is limited by HBM.
    # Start with a small batch size like 4 and increase until you find the limit.
    batch_size = 32 
    all_outputs = []
    
    logging.info(f"Processing {len(prompts)} prompts in batches of {batch_size}...")
    
    benchmark_start_time = time.time()
    try:
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i:i+batch_size]
            logging.info(f"Processing batch {i//batch_size + 1}...")
            
            outputs = engine.generate(
                batch_prompts,
                sampling_params=sampling_params,
            )
            all_outputs.extend(outputs)

        benchmark_duration = time.time() - benchmark_start_time
        
        # Log the detailed benchmark results
        log_benchmark_metrics(all_outputs, benchmark_duration, len(prompts), logger)

    finally:
        logging.info("Terminating eSurge engine.")
        engine.terminate()

if __name__ == "__main__":
    main()
