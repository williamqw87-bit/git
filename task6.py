from transformers import BertTokenizer, GPT2LMHeadModel
import torch

model_name = "uer/gpt2-chinese-cluecorpussmall"
tokenizer = BertTokenizer.from_pretrained(model_name)
model = GPT2LMHeadModel.from_pretrained(model_name)
model.eval()

prompt = "如果我拥有一台时间机器"
input_ids = tokenizer.encode(prompt, return_tensors="pt")

with torch.no_grad():
    output = model.generate(
        input_ids,
        max_length=200,
        do_sample=True,
        temperature=0.9,
        top_p=0.9,
        repetition_penalty=1.2,
        pad_token_id=tokenizer.eos_token_id
    )

generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
# 去掉字符间空格
generated_text = generated_text.replace(" ", "")
print("续写结果：")
print(generated_text)