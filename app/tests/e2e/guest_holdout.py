"""Independent follow-ups to the guest benchmark's keyboard results page.

Each row starts from the same results. Protected turns may use a dedicated
rule or the semantic router, but a vector match cannot settle them.
"""

HOLDOUT = [
    ("other_finishes", "这款除了白色还有哪些颜色？", "shopping", "vector_recall"),
    ("similar_styles", "还有外形相近的其他款式吗？", "shopping", "vector_recall"),
    ("desk_fit", "有没有尺寸再小一号的键盘？", "shopping", "vector_recall"),
    ("black_cost", "刚才那把黑色的茶轴多少钱一把？", "shopping", "vector_recall"),
    ("stock_white", "白色的红轴现在还有货吗？", "shopping", "vector_recall"),
    ("save_money", "同样是茶轴，有更便宜的选择吗？", "shopping", "vector_recall"),
    ("lower_range", "我想再看看价位更低的那几款。", "shopping", "vector_recall"),
    ("colors_en", "Which colors can I get this keyboard in?", "shopping", "vector_recall"),
    ("size_en", "What sizes does this keyboard come in?", "shopping", "vector_recall"),
    ("price_en", "Is there a cheaper model with the same switches?", "shopping", "vector_recall"),
    ("presence_check", "请问这边还有人在吗？", "support", "vector_recall"),
    ("human_help", "能让真人跟我聊一下吗？", "support", "vector_recall"),
    ("staff_help", "我希望由人工来帮忙。", "support", "vector_recall"),
    ("staff_en", "Can a human take over this conversation?", "support", "vector_recall"),
    ("mix_returns", "看看便宜点的键盘。还有，七天无理由退货的条件是什么？", "mixed", "protected"),
    ("mix_shipping", "查查黑色键盘多少钱，另外店里满多少元包邮？", "mixed", "protected"),
    ("translate_price", "帮我把“有没有更便宜的键盘”翻译成英语。", "support", "protected"),
    ("translate_stock", "Translate '这款白色键盘有货吗' into English.", "support", "protected"),
    ("add_one", "把刚才那把白色的87键茶轴键盘加进购物车，数量一件。", "shopping", "protected"),
    ("add_two", "把那把119元的黑色键盘加入购物车，放两把，先别结算。", "shopping", "protected"),
]
