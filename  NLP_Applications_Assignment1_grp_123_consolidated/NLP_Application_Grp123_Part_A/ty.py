import numpy as np 
import pandas as pd 

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))


import os
import numpy as np
import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    TrainingArguments,
    Trainer,
    DefaultDataCollator,
    pipeline
)


class Config:
    MODEL_CHECKPOINT = "bert-base-uncased"
    MAX_LENGTH = 384
    DOC_STRIDE = 128
    BATCH_SIZE = 8
    NUM_EPOCHS = 2
    LEARNING_RATE = 2e-5
    WEIGHT_DECAY = 0.01
    MODEL_OUTPUT_DIR = "models/bert_qa_model"
    TOKENIZER_OUTPUT_DIR = "models/bert_qa_tokenizer"

cfg = Config()
print("Device:", "cuda" if torch.cuda.is_available() else "cpu")


raw_datasets = load_dataset("squad")

raw_datasets = {
    "train": raw_datasets["train"].select(range(5000)),
    "validation": raw_datasets["validation"].select(range(500))
}


# Convert a small slice to pandas
tokenized_df = raw_datasets["train"].select(range(5)).to_pandas()

# Display first 5 columns
tokenized_df.iloc[:, :5]

tokenizer = AutoTokenizer.from_pretrained(cfg.MODEL_CHECKPOINT, use_fast=True)

def preprocess_function(examples):
    questions = [q.strip() for q in examples["question"]]
    contexts = examples["context"]

    tokenized = tokenizer(
        questions,
        contexts,
        truncation="only_second",
        max_length=cfg.MAX_LENGTH,
        stride=cfg.DOC_STRIDE,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length",
    )

    sample_mapping = tokenized.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized.pop("offset_mapping")

    start_positions = []
    end_positions = []

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized["input_ids"][i]
        cls_index = input_ids.index(tokenizer.cls_token_id)

        seq_ids = tokenized.sequence_ids(i)
        sample_idx = sample_mapping[i]
        answers = examples["answers"][sample_idx]

        if len(answers["text"]) == 0:
            start_positions.append(cls_index)
            end_positions.append(cls_index)
            continue

        start_char = answers["answer_start"][0]
        end_char = start_char + len(answers["text"][0])

        token_start = 0
        while seq_ids[token_start] != 1:
            token_start += 1

        token_end = len(input_ids) - 1
        while seq_ids[token_end] != 1:
            token_end -= 1

        if not (offsets[token_start][0] <= start_char and offsets[token_end][1] >= end_char):
            start_positions.append(cls_index)
            end_positions.append(cls_index)
        else:
            while offsets[token_start][0] <= start_char:
                token_start += 1
            while offsets[token_end][1] >= end_char:
                token_end -= 1

            start_positions.append(token_start - 1)
            end_positions.append(token_end + 1)

    tokenized["start_positions"] = start_positions
    tokenized["end_positions"] = end_positions

    return tokenized


tokenized_datasets = {}
tokenized_datasets["train"] = raw_datasets["train"].map(
    preprocess_function,
    batched=True,
    remove_columns=raw_datasets["train"].column_names,
)
tokenized_datasets["validation"] = raw_datasets["validation"].map(
    preprocess_function,
    batched=True,
    remove_columns=raw_datasets["validation"].column_names,
)

import os
os.environ["WANDB_DISABLED"] = "true"


model = AutoModelForQuestionAnswering.from_pretrained(cfg.MODEL_CHECKPOINT)

training_args = TrainingArguments(
    output_dir=cfg.MODEL_OUTPUT_DIR,
    eval_strategy="epoch",
    learning_rate=cfg.LEARNING_RATE,
    per_device_train_batch_size=cfg.BATCH_SIZE,
    per_device_eval_batch_size=cfg.BATCH_SIZE,
    num_train_epochs=cfg.NUM_EPOCHS,
    weight_decay=cfg.WEIGHT_DECAY,
    logging_steps=50,
    save_strategy="epoch",
    report_to="none",
)


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["validation"],
    data_collator=DefaultDataCollator(),
)

trainer.train()


trainer.save_model(cfg.MODEL_OUTPUT_DIR)
tokenizer.save_pretrained(cfg.TOKENIZER_OUTPUT_DIR)




import evaluate
metric = evaluate.load("squad")

def compute_metrics(eval_preds):
    predictions, labels = eval_preds
    preds = []
    refs = []

    for i in range(len(predictions[0])):
        start = np.argmax(predictions[0][i])
        end = np.argmax(predictions[1][i])
        answer = tokenizer.decode(
            tokenized_datasets$["validation"][i]["input_ids"][start:end+1],
            skip_special_tokens=True
        )

        preds.append({
            "id": str(i),
            "prediction_text": answer
        })

        refs.append({
            "id": str(i),
            "answers": raw_datasets["validation"][i]["answers"]
        })

    return metric.compute(predictions=preds, references=refs)

# trainer.evaluate()

metrics = trainer.evaluate()
metrics

import matplotlib.pyplot as plt

val_loss = metrics["eval_loss"]

plt.figure(figsize=(6, 4))
plt.bar(["Validation Loss"], [val_loss], color="steelblue")

plt.ylabel("Loss")
plt.title("Validation Loss After Fine-tuning BERT")

# Add numeric label
plt.text(0, val_loss, f"{val_loss:.3f}", 
         ha="center", va="bottom", fontsize=11)

plt.ylim(0, val_loss * 1.4)
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.show()

em = metrics.get("eval_exact_match", 0)
f1 = metrics.get("eval_f1", 0)

fig, ax1 = plt.subplots(figsize=(7, 4))

# Loss bar
ax1.bar(["Loss"], [metrics["eval_loss"]], color="salmon")
ax1.set_ylabel("Loss")

# Metrics line
ax2 = ax1.twinx()
ax2.plot(["EM", "F1"], [em, f1], marker="o", color="black")
ax2.set_ylabel("Score (%)")

plt.title("Validation Loss and QA Performance Metrics")
plt.grid(True)
plt.show()



qa_pipe = pipeline(
    "question-answering",
    model=cfg.MODEL_OUTPUT_DIR,
    tokenizer=cfg.TOKENIZER_OUTPUT_DIR,
)

qa_pipe(
    question="What is the capital of France?",
    context="Paris is the capital of France. It is known for the Eiffel Tower."
)


# Load pipeline (already fine-tuned & saved)
from transformers import pipeline

qa_pipe = pipeline(
    "question-answering",
    model=cfg.MODEL_OUTPUT_DIR,
    tokenizer=cfg.TOKENIZER_OUTPUT_DIR,
)

tests = [
    {
        "question": "What is the capital of France?",
        "context": "Paris is the capital of France. It is known for the Eiffel Tower."
    },
    {
        "question": "Where was Albert Einstein born?",
        "context": "Albert Einstein was born in Ulm, Germany, in 1879."
    },
    {
        "question": "Who developed the theory of relativity?",
        "context": "The theory of relativity was developed by Albert Einstein."
    },
    {
        "question": "What company designs the iPhone?",
        "context": "The iPhone is designed by Apple and assembled in China."
    },
    {
        "question": "Which planet is known as the Red Planet?",
        "context": "Mars is often called the Red Planet because of its reddish appearance."
    }
]

predicted_answers = []

for i, ex in enumerate(tests, 1):
    result = qa_pipe(question=ex["question"], context=ex["context"])
    predicted_answers.append(result["score"])

    print(f"Test {i}")
    print("QUESTION:", ex["question"])
    print("ANSWER:", result["answer"])
    print("SCORE:", round(result["score"], 4))
    print("-" * 50)


context_lengths = [len(t["context"].split()) for t in tests]

plt.figure(figsize=(6, 4))
plt.scatter(context_lengths, predicted_answers)
plt.xlabel("Context Length (words)")
plt.ylabel("Confidence Score")
plt.title("Context Length vs Model Confidence")
plt.grid(True)
plt.show()


question_lengths = [len(t["question"].split()) for t in tests]

plt.figure(figsize=(6, 4))
plt.scatter(question_lengths, predicted_answers)
plt.xlabel("Question Length (words)")
plt.ylabel("Confidence Score")
plt.title("Question Length vs Model Confidence")
plt.grid(True)
plt.show()


import matplotlib.pyplot as plt

# Create labels AFTER predictions are generated
labels = [f"Q{i}" for i in range(1, len(predicted_answers) + 1)]

plt.figure(figsize=(7, 4))

plt.bar(labels, predicted_answers, alpha=0.7, label="Confidence Score")
plt.plot(labels, predicted_answers, marker="o")

plt.xlabel("Test Queries")
plt.ylabel("Confidence Score")
plt.title("QA Model Confidence Across Test Queries")
plt.legend()
plt.grid(axis="y")

plt.show()

