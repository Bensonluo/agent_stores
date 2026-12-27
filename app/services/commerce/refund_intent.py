"""Evidence for preparing a refund review, never permission to issue one."""

import re

# An affirmative, whole-order request without a separate identifier can only
# select a sole paid order. The caller also checks negations, partial scope,
# conditional language and foreign merchants before resolving a target.
_WHOLE = re.compile(
    r"整(?:个订单|笔订单|单)|全(?:额退款|部退)|(?:订单|这单).{0,6}(?:全退|全部退)"
    r"|\b(?:full(?:[ -]order)? refund|(?:whole|entire) (?:order|purchase))\b",
    re.I,
)
_REQUEST = re.compile(
    r"(?:申请|请求|要求|办理|发起|改为|我要|我想|请|帮我|给我|麻烦|需要).{0,52}退"
    r"|^(?:退整单|整单退款|全额退款)$"
    r"|\b(?:request|want|please|would like|apply for|need)\b.{0,80}\brefund\b"
    r"|^refund (?:my|the|this) (?:entire|whole) order$",
    re.I,
)
_OTHER = re.compile(
    r"\d|[_“”「」\"‘’]|编号|订单号|前一|第[一二三四五]|另一|其他|上次|多笔|两笔|每笔|所有订单|"
    r"确认|已|进度|状态|记录|查询|查看|到账|多久|不|先别|暂停|假如|假设|之前|举例|翻译|"
    r"同时|顺便|推荐|下单|加购|购物车|转人工|[，,。；;！!\n]|"
    r"\b(?:confirm|already|status|check|track|when|explain|translate|all orders|other|another|first|last|previous|and|or|except)\b",
    re.I,
)


def requests_whole_order(message: str) -> bool:
    text = message.strip().rstrip("。.!！").strip()
    return bool(
        1 <= len(text) <= 160
        and _WHOLE.search(text)
        and _REQUEST.search(text)
        and not _OTHER.search(text)
    )


def claims_refund_confirmation(text: str) -> bool:
    """An assistant-authored promise cannot substitute for a staged receipt."""
    if not re.search(r"退款|退单|\brefund\b", text, re.I):
        return False
    return bool(
        re.search(
            r"(?:已|为你|为您|帮你|帮您).{0,45}(?:暂存|提交|受理|登记|发起|申请了|办理|准备好)"
            r"|退款(?:申请)?.{0,24}(?:待确认|等待.{0,6}确认|已保存|已暂存|已提交|已受理|已完成|成功)"
            r"|(?:请|直接|只需|单独).{0,20}(?:回复|输入).{0,12}确认(?:整单)?退款"
            r"|\b(?:staged|submitted|prepared|initiated|processed|issued|pending confirmation|awaiting (?:your )?confirmation)\b"
            r"|\b(?:reply|type|say)\b.{0,25}\bconfirm (?:the )?refund\b",
            text,
            re.I,
        )
    )
