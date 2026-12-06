import json
import re
import pandas as pd
from langdetect import detect_langs, DetectorFactory  
DetectorFactory.seed = 0  

with open("data/test_queries.json", encoding="utf-8") as f: 
    data = json.load(f)



df = pd.json_normalize(data, record_path="reviews", meta="query_id")
df = df.rename(columns={"text": "review"})
# 컬럼: review, rating, helpful_vote, verified_purchase, timestamp, query_id


def lang(t):
    t = re.sub(r"<[^>]+>|\[\[VIDEOID:[^\]]*\]\]", " ", t or "")   # <br />, 영상 태그 제거
    if len(t.strip()) < 20:
        return "short"            # "Great item" 같은 짧은 리뷰는 판별이 부정확해서 따로 분류
    try:
        top = detect_langs(t)[0]
        return top.lang if top.prob >= 0.9 else "unsure"
    except Exception:
        return "unk"

df["lang"] = df["review"].map(lang)

print(df["lang"].value_counts())                       # 리뷰 단위 언어 분포
non_en = ~df["lang"].isin(["en", "short", "unsure"])
print("영어 아닌 리뷰가 하나라도 있는 쿼리 비율:",
      non_en.groupby(df["query_id"]).any().mean())
print(df.loc[non_en, ["query_id", "lang", "review"]].head(10))   # 실제 예시 확인