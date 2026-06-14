import pandas as pd
import jieba
from gensim.models import Word2Vec
df = pd.read_csv("train.csv")

print(df.head())
sentences = []

for text in df["comment"]:
    words = list(jieba.cut(str(text)))
    sentences.append(words)

print(sentences[:2])
model = Word2Vec(
    sentences,
    vector_size=100,
    window=5,
    min_count=1,
    workers=4,
    sg=1
)

print("模型训练完成")
vector = model.wv["环境"]

print(vector)

print("形状：", vector.shape)
result = model.wv.most_similar(
    "好吃",
    topn=3
)

print(result)
sim1 = model.wv.similarity(
    "好吃",
    "美味"
)

sim2 = model.wv.similarity(
    "好吃",
    "蟑螂"
)

print("好吃和美味的相似度：", sim1)

print("好吃和蟑螂的相似度：", sim2)
result = model.wv.most_similar(
    positive=["餐厅", "聚会"],
    negative=["安静"],
    topn=1
)

print(result)