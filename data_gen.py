from datasets import load_dataset,load_from_disk
from distilabel.models import vLLM
from distilabel.pipeline import Pipeline
from distilabel.steps.tasks import TextGeneration


prompt_template = """\
You will be given a problem. Please reason step by step, and put your final answer within \boxed{}:
{{ instruction }}"""
# prompt_template = """\
# You will be given a problem. Please give your answer:
# {{ instruction }}"""

dataset = load_dataset("vicgalle/alpaca-gpt4", split="train")
filtered_dataset = dataset.filter(lambda example: len(example["input"])==0)
sampled_dataset=filtered_dataset.select(range(31000))
model_id = "../models/Qwen2.5-7B"  # Exchange with another smol distilled r1

with Pipeline(
    name="distill-Qwen2.5-7B-reason",
    description="A pipeline to generate data from Qwen2.5-7B reason",
) as pipeline:

    llm = vLLM(
        cuda_devices=[4],
        model=model_id,
        tokenizer=model_id,
        extra_kwargs={
            "tensor_parallel_size": 1,
            "max_model_len": 4096,
        },
        generation_kwargs={
            "temperature": 0.6,
            "max_new_tokens": 4096,
        },
    )
    prompt_column = "instruction"
    text_generation = TextGeneration(
        llm=llm, 
        template=prompt_template,
        num_generations=1,
        input_mappings={"instruction": prompt_column} if prompt_column is not None else {}
    )


if __name__ == "__main__":
    distiset = pipeline.run(dataset=sampled_dataset)
    distiset.save_to_disk("distilabel-dataset-Qwen2.5-7B-31k-reason")
    # distiset=load_from_disk("distilabel-dataset-Llama-3.1-8B-52k/default/train")
    # # print(distiset)
    distiset.push_to_hub(repo_id="billhdzhao/alpaca-Qwen2.5-7B-31k-reason")