"""Curated domains shared by shopping interpretation and catalog discovery."""

# The fixed domain frame for dynamic category minting: curated domains plus
# the general fallback. Grows only through code releases, never at runtime;
# a unit test pins it to the provider taxonomy's actual domains.
DOMAIN_FRAME: tuple[tuple[str, str], ...] = (
    ("food", "食品生鲜酒水"),
    ("digital", "数码电子"),
    ("appliances", "家用电器"),
    ("office_electronics", "办公设备与电脑配件"),
    ("beauty", "美妆个护"),
    ("apparel", "服饰"),
    ("shoes_bags", "鞋靴箱包"),
    ("accessories", "配饰钟表眼镜"),
    ("mother_baby", "母婴童品"),
    ("home_daily", "家居日用与清洁"),
    ("home_textile", "家纺床品"),
    ("kitchen", "厨房餐具"),
    ("furniture", "家具"),
    ("sports", "运动户外健身"),
    ("entertainment", "图书文娱乐器潮玩"),
    ("pets", "宠物用品"),
    ("auto", "汽车用品"),
    ("health", "健康器械保健"),
    ("general", "其他日常好物（兜底域，仅在以上都不贴合时使用）"),
)
