import jieba

# 1. 精确模式
text = "我来到北京清华大学"
print("精确模式：")
print("/".join(jieba.cut(text)))

# 2. 全模式
print("全模式：")
print("/".join(jieba.cut(text, cut_all=True)))

# 3. 搜索引擎模式
text = "小明硕士毕业于中国科学院计算所，后在日本京都大学深造"
print("搜索引擎模式：")
print("/".join(jieba.cut_for_search(text)))

# 4. 加载自定义词典
jieba.load_userdict("userdict.txt")

text = "lzw即将是自然语言处理方面的高手。"

print("自定义词典测试：")
print("/".join(jieba.cut(text, HMM=False)))