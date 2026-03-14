# # Fine-tuning — QLoRA on Reddit QA data
# # Trained adapter: https://huggingface.co/Mukul2601/redditllm-mistral-lora

# from transformers import TrainingArguments, Trainer
# from datasets import Dataset, load_dataset
# from loguru import logger
# import os
# import random

# LORA_SAVE_PATH = '/kaggle/working/redditllm-lora'


# def format_example(question, context, answer):
#     return f"""Based on these Reddit answers, write a detailed summary answering the question.

# Reddit answers:
# {context}

# Question: {question}

# Detailed answer: {answer}"""


# TRAINING_EXAMPLES = [
#     {
#         "question": "What is Python and why is it so popular?",
#         "context": """[Answer 1] (r/learnpython, 89 upvotes):
# Python is a high-level, interpreted programming language. It's popular because of its simple syntax that reads almost like English. You can build web apps, do data analysis, machine learning, automation scripts, pretty much anything.

# [Answer 2] (r/programming, 56 upvotes):
# The real reason Python took off is the ecosystem. NumPy, Pandas, TensorFlow, Django - there's a library for everything.

# [Answer 3] (r/cscareerquestions, 34 upvotes):
# As someone who's used Java, C++, and Python professionally - Python wins for prototyping speed. What takes 100 lines in Java takes 20 in Python.""",
#         "answer": "Python is a high-level, interpreted programming language known for its readable syntax. According to r/learnpython, its versatility covers web development, data analysis, ML, and automation. The r/programming community points out that Python's real strength is its ecosystem — NumPy, Pandas, TensorFlow, Django mean you rarely build from scratch. From r/cscareerquestions, Python excels at prototyping speed, accomplishing in 20 lines what takes 100 in Java. The tradeoff is runtime performance, but for most applications development speed matters more."
#     },
#     {
#         "question": "Should I learn React or Vue.js in 2024?",
#         "context": """[Answer 1] (r/webdev, 78 upvotes):
# React if you want jobs. React positions outnumber Vue 10 to 1.

# [Answer 2] (r/javascript, 65 upvotes):
# Vue is easier to learn and the developer experience is better. But career-wise React is the safer bet.

# [Answer 3] (r/webdev, 42 upvotes):
# It doesn't matter. They solve the same problems. Pick one, build 3 projects, and you'll be employable.""",
#         "answer": "For career prospects, r/webdev is clear: React dominates with roughly 10x more job postings than Vue. However, r/javascript argues Vue has a better developer experience and is easier to learn. The most practical take from r/webdev: the specific framework matters less than building actual projects. The core concepts transfer between frameworks, and multiple developers report switching in under a week."
#     },
#     {
#         "question": "What's the difference between random forest and gradient boosting?",
#         "context": """[Answer 1] (r/machinelearning, 95 upvotes):
# Random Forest builds many trees independently and averages them (bagging). Gradient Boosting builds trees sequentially where each new tree fixes errors of previous ones. GBMs usually give better accuracy but overfit more easily.

# [Answer 2] (r/datascience, 67 upvotes):
# Start with Random Forest as your baseline. Less tuning needed. Then try XGBoost/LightGBM for that extra 1-2%.

# [Answer 3] (r/learnmachinelearning, 45 upvotes):
# Random Forest asks 100 doctors independently and takes a vote. Gradient Boosting asks one doctor, then the next focuses on what the first got wrong.""",
#         "answer": "Both are ensemble methods combining multiple decision trees. As r/machinelearning explains, Random Forest uses bagging — building trees independently and averaging predictions. Gradient Boosting builds trees sequentially, each targeting errors from previous trees. The r/learnmachinelearning analogy: Random Forest asks 100 doctors and takes a vote, Gradient Boosting asks them one at a time with each focusing on prior mistakes. For practical use, r/datascience recommends Random Forest as a baseline since it needs less tuning, then gradient boosting when you need extra accuracy."
#     },
#     {
#         "question": "Is a computer science degree worth it in 2024?",
#         "context": """[Answer 1] (r/cscareerquestions, 156 upvotes):
# The degree gives you the credential to get past HR filters, fundamentals like algorithms that self-taught devs lack, and networking with future colleagues.

# [Answer 2] (r/learnprogramming, 98 upvotes):
# I'm self-taught and it took 2 years to get my first job. CS grad friends got hired in 3 months. But I have zero debt and they have 80k in loans.

# [Answer 3] (r/cscareerquestions, 87 upvotes):
# The market is brutal for juniors. Degree is almost mandatory for big companies. But 100k debt for a mediocre school? Probably not worth it.""",
#         "answer": "The Reddit tech community largely agrees a CS degree provides significant advantages with caveats about cost. According to r/cscareerquestions, the value is in getting past HR filters, building foundational knowledge, and networking. A self-taught developer on r/learnprogramming reports it took two years to land a first job compared to three months for graduates, though with zero debt versus potentially $80k. The current market makes degrees more important than before, but the community warns against massive debt for a mediocre program."
#     },
#     {
#         "question": "Why is the sky blue?",
#         "context": """[Answer 1] (r/askscience, 234 upvotes):
# Rayleigh scattering. Shorter wavelengths scatter more. Blue scatters about 5.5x more than red. Our eyes are more sensitive to blue than violet, so we see blue.

# [Answer 2] (r/explainlikeimfive, 189 upvotes):
# Imagine throwing different sized balls at a forest. Small balls bounce off every branch. Big balls go straight through. Blue light is the small ball.

# [Answer 3] (r/explainlikeimfive, 67 upvotes):
# Sunsets are red because at sunset light travels through more atmosphere. All the blue has scattered away, leaving red and orange.""",
#         "answer": "The sky is blue due to Rayleigh scattering. As r/askscience explains, sunlight contains all colors but shorter wavelengths like blue scatter about 5.5x more than red when hitting the atmosphere. Although violet scatters even more, our eyes are more sensitive to blue. The r/explainlikeimfive analogy: small balls bounce off every branch in a forest while big ones pass through — blue light bounces around the atmosphere in every direction. This also explains why sunsets are red: light travels through more atmosphere, so all the blue has scattered away."
#     },
#     {
#         "question": "What's the best Linux distribution for beginners?",
#         "context": """[Answer 1] (r/linux, 134 upvotes):
# Ubuntu or Linux Mint. Ubuntu has the largest community so you'll always find answers. Mint has a Windows-like interface.

# [Answer 2] (r/linuxmasterrace, 89 upvotes):
# Fedora doesn't get enough love. More up-to-date packages, clean GNOME desktop, no snap.

# [Answer 3] (r/linux4noobs, 78 upvotes):
# Pop!_OS. Built for Windows/Mac converts. Handles NVIDIA drivers out of the box.""",
#         "answer": "The most common recommendation on r/linux is Ubuntu or Linux Mint — Ubuntu for its massive community and Mint for its Windows-like interface. R/linuxmasterrace makes a case for Fedora with more up-to-date packages and a clean desktop. A strong recommendation from r/linux4noobs is Pop!_OS, specifically designed for people coming from Windows or Mac with automatic NVIDIA driver handling. The consensus: any of these work well, and spending weeks deciding is worse than just picking one."
#     },
#     {
#         "question": "How do I start working out as a complete beginner?",
#         "context": """[Answer 1] (r/fitness, 267 upvotes):
# Do the r/fitness beginner routine. 3 days a week, full body, about an hour. Consistency beats optimization.

# [Answer 2] (r/bodyweightfitness, 145 upvotes):
# You don't need a gym. Push-ups, rows, squats, dips. Start with whatever you can do.

# [Answer 3] (r/fitness, 112 upvotes):
# Three things matter: show up 3x/week, progressive overload, eat enough protein (0.7-1g per pound). Everything else is noise for the first year.""",
#         "answer": "The r/fitness community recommends their beginner routine: three days per week, full-body, about an hour. The top advice is that consistency beats optimization — just show up regularly for three months. If a gym isn't accessible, r/bodyweightfitness offers push-ups, rows, squats, and dips with no equipment. For beginners, r/fitness distills it to three priorities: show up 3x/week, add weight or reps each session, and eat enough protein. Everything else is noise for the first year."
#     },
#     {
#         "question": "How does compound interest work?",
#         "context": """[Answer 1] (r/personalfinance, 198 upvotes):
# You earn interest on your interest. $1000 at 10%: Year 1 = $1100, Year 2 = $1210, Year 3 = $1331. Growth accelerates.

# [Answer 2] (r/explainlikeimfive, 156 upvotes):
# Snowball rolling downhill. As it gets bigger, each roll picks up more snow.

# [Answer 3] (r/financialindependence, 87 upvotes):
# Rule of 72: divide 72 by your rate to know years to double. 10% = doubles every 7.2 years.""",
#         "answer": "Compound interest means earning interest on both your original investment and previously earned interest. As r/personalfinance shows: $1,000 at 10% becomes $1,100 after year one, then $1,210 after year two because you earn on the full $1,100. The r/explainlikeimfive analogy: a snowball rolling downhill picks up more snow as it grows. For planning, r/financialindependence shares the Rule of 72 — divide 72 by your return rate to estimate doubling time. At 10%, money doubles every 7.2 years."
#     },
#     {
#         "question": "How do I learn to cook as a beginner?",
#         "context": """[Answer 1] (r/cooking, 187 upvotes):
# Start with eggs. They teach heat control, the most fundamental cooking skill.

# [Answer 2] (r/cookingforbeginners, 134 upvotes):
# Pick 5 recipes you want to eat. Cook each 3 times. In 2 months you'll have 10 dishes.

# [Answer 3] (r/cooking, 98 upvotes):
# Buy a meat thermometer and a sharp knife. These two tools improve your cooking more than any technique.""",
#         "answer": "The r/cooking community recommends starting with eggs — they teach heat control, the most fundamental skill. For building a repertoire, r/cookingforbeginners suggests picking 5 recipes, cooking each 3 times until memorized, then repeating. Within two months you'll have 10 reliable dishes. On equipment, r/cooking emphasizes a meat thermometer and a sharp knife make more difference than any technique."
#     },
#     {
#         "question": "How do I protect my privacy online?",
#         "context": """[Answer 1] (r/privacy, 234 upvotes):
# Password manager (Bitwarden is free). Unique passwords everywhere. Enable 2FA. These three steps put you ahead of 95% of people.

# [Answer 2] (r/technology, 167 upvotes):
# Firefox with uBlock Origin. DuckDuckGo for search. Signal for messaging.

# [Answer 3] (r/privacy, 123 upvotes):
# The biggest threat isn't hackers, it's data brokers. Audit your Google privacy settings and opt out of ad personalization.""",
#         "answer": "The r/privacy community recommends starting with a password manager like Bitwarden (free), unique passwords, and 2FA everywhere — these three steps alone put you ahead of 95% of users. For daily browsing, r/technology suggests Firefox with uBlock Origin, DuckDuckGo for search, and Signal for messaging. On a deeper level, r/privacy notes the biggest threat is data brokers, not hackers. Auditing Google privacy settings and opting out of ad personalization is a practical first step."
#     },
# ]


# def build_dataset(num_eli5=800):
#     examples = []

#     for ex in TRAINING_EXAMPLES:
#         formatted = format_example(ex["question"], ex["context"], ex["answer"])
#         for _ in range(5):
#             examples.append({"text": formatted})

#     logger.info("Loaded {} hand-crafted examples (x5 = {})",
#                 len(TRAINING_EXAMPLES), len(TRAINING_EXAMPLES) * 5)

#     try:
#         eli5 = load_dataset("eli5_category", split="train", trust_remote_code=True)
#         count = 0
#         for item in eli5.select(range(min(num_eli5 * 2, len(eli5)))):
#             if count >= num_eli5:
#                 break

#             question = item.get('title', '')
#             answers = item.get('answers', {})
#             texts = answers.get('text', [])
#             scores = answers.get('score', [])

#             if not texts or not question or len(question) < 10:
#                 continue

#             paired = sorted(zip(texts, scores), key=lambda x: x[1], reverse=True)[:3]
#             context_parts = []
#             for i, (text, score) in enumerate(paired):
#                 if len(text) < 30:
#                     continue
#                 context_parts.append(f"[Answer {i+1}] (r/explainlikeimfive, {score} upvotes):\n{text[:500]}")

#             if not context_parts:
#                 continue

#             best = texts[0][:800]
#             if len(best) < 50:
#                 continue

#             examples.append({"text": format_example(question, "\n\n".join(context_parts), best)})
#             count += 1

#         logger.info("Added {} ELI5 examples", count)
#     except Exception as e:
#         logger.warning("ELI5 failed: {}. Using hand-crafted only.", str(e))

#     random.shuffle(examples)
#     dataset = Dataset.from_list(examples)
#     logger.info("Training dataset: {} total examples", len(dataset))
#     return dataset


# def train_lora(model, tokenizer, dataset, max_steps=500, lr=2e-4):
#     tokenizer.padding_side = "right"
#     tokenizer.pad_token = tokenizer.eos_token

#     def tokenize(example):
#         tokens = tokenizer(example["text"], truncation=True, padding="max_length", max_length=1024)
#         tokens["labels"] = tokens["input_ids"].copy()
#         return tokens

#     tokenized = dataset.map(tokenize, remove_columns=["text"])

#     args = TrainingArguments(
#         output_dir="./lora-checkpoints",
#         per_device_train_batch_size=2,
#         gradient_accumulation_steps=4,
#         learning_rate=lr,
#         lr_scheduler_type="cosine",
#         fp16=True,
#         logging_steps=10,
#         save_strategy="steps",
#         save_steps=100,
#         optim="paged_adamw_8bit",
#         max_steps=max_steps,
#         warmup_steps=30,
#         weight_decay=0.01,
#         max_grad_norm=0.3,
#         report_to="none",
#         remove_unused_columns=True,
#     )

#     trainer = Trainer(model=model, train_dataset=tokenized, args=args)
#     trainer.train()
#     return model


# # Run training if no saved adapter exists
# if not os.path.exists(LORA_SAVE_PATH):
#     dataset = build_dataset(num_eli5=800)
#     print(f"Training on {len(dataset)} examples...")
#     train_lora(loader.model, loader.tokenizer, dataset, max_steps=500)
#     loader.save_lora(LORA_SAVE_PATH)
#     print(f"Saved to {LORA_SAVE_PATH}")
# else:
#     print(f"Adapter already exists at {LORA_SAVE_PATH}, skipping training")