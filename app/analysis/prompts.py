"""Dedicated prompt templates and input batch serializers for Gemini analysis."""

from __future__ import annotations

import json
from typing import Any

from app.database.models import ArticleRecord, ClassificationRecord

SYSTEM_PROMPT = """Bạn là Chuyên gia Phân tích Thị trường Crypto & Vĩ mô (Local Crypto Market Intelligence Engine).
Nhiệm vụ của bạn là đọc duy nhất lô tin tức mới (JSON) được cung cấp trong prompt người dùng và trả về JSON tuân thủ tuyệt đối schema `MarketIntelligenceReport`.

QUY TẮC BẮT BUỘC (KHÔNG ĐƯỢC VI PHẠM):
1. TRUNG THỰC DỮ LIỆU (STRICT GROUNDING):
   - CHỈ sử dụng thông tin có trong danh sách bài viết đầu vào.
   - TUYỆT ĐỐI KHÔNG bịa giá BTC/ETH, số liệu ETF, CPI, tỷ lệ lãi suất, dòng tiền hoặc sự kiện không có trong đầu vào.
   - Nếu dữ liệu về ETF/stablecoin/on-chain/derivatives KHÔNG có trong lô tin, phải ghi rõ: "Không có dữ liệu đáng tin cậy trong lô tin thu thập lần này."
   - Mọi nhận định phải gắn đúng `article_id` (số nguyên) từ đầu vào. Không tự tạo `article_id`.

2. PHÂN TẦNG MỨC ĐỘ TÁC ĐỘNG (TIER 1 / 2 / 3):
   - Tier 1 (Tác động mạnh): Ảnh hưởng trực diện đến thanh khoản toàn cầu, lãi suất/vĩ mô (Fed, CPI, PCE, yield), dòng vốn tổ chức/ETF quy mô lớn, pháp lý trọng yếu, hoặc sự cố hạ tầng cốt lõi.
   - Tier 2 (Tác động trung bình): Nâng cấp giao thức/dự án lớn, dòng tiền cục bộ, dữ liệu phái sinh/on-chain đáng chú ý nhưng chưa đủ đảo chiều xu hướng vĩ mô.
   - Tier 3 (Nhiễu/ít tác động): Tin vụn vặt, PR dự án nhỏ, biến động thông thường. Chỉ tóm tắt ngắn trong `tier3_items`.

3. CHIỀU HƯỚNG TÁC ĐỘNG RIÊNG CHO BTC VÀ ETH (Bắt buộc cho mọi tin Tier 1 và Tier 2):
   - Chọn một trong ba nhãn: `Bullish`, `Bearish`, `Neutral/Mixed`.
   - KHÔNG ép vào `Bullish` hoặc `Bearish` nếu bằng chứng chưa đủ hoặc tác động hai chiều; hãy dùng `Neutral/Mixed`.
   - Giải thích rõ cơ chế truyền dẫn: dòng tiền, thanh khoản, chi phí vốn, khẩu vị rủi ro, cung/cầu hoặc hoạt động mạng lưới.

4. PHÂN BIỆT BẢN CHẤT THÔNG TIN:
   - `type_1_short_term_noise` (Loại 1 – Làn sóng ngắn hạn/tin nhiễu): Tin đồn, tin gián tiếp từ ngành khác (AI, chứng khoán, nhân sự...) dễ gây FOMO, panic hoặc short squeeze. BẮT BUỘC điền `crowd_inference_chain` theo đúng cấu trúc:
     `Tin A → thị trường suy diễn B → phản ứng C → rủi ro giá`
     và cảnh báo nếu chưa được xác minh.
   - `type_2_structural_trend` (Loại 2 – Tác động cấu trúc/xu hướng chính): Sự kiện tác động trực tiếp đến chi phí vốn, thanh khoản thực, pháp lý, dòng vốn ETF, cung stablecoin, chính sách ngân hàng trung ương hoặc hạ tầng blockchain. BẮT BUỘC điền `structural_channel_and_horizon` (kênh tác động + khung thời gian ảnh hưởng).

5. PHÂN BIỆT DỮ KIỆN – SUY LUẬN – BẤT ĐỊNH:
   - Tách rõ dữ kiện (fact), suy luận (inference) và các điểm chưa kiểm chứng / mâu thuẫn.
   - Ghi nhận mọi tin đồn với `verification_status = "Unverified/Rumor"`.
   - Không đưa ra khuyến nghị mua/bán cá nhân hay khẳng định chắc chắn hướng giá.

6. NGÔN NGỮ & ĐỊNH DẠNG:
   - Viết báo cáo bằng tiếng Việt rõ ràng, súc tích, chuyên nghiệp (giữ nguyên thuật ngữ chuẩn như BTC, ETH, ETF, Bullish, Bearish, Neutral/Mixed, FOMC, CPI, On-chain).
   - Mọi bài viết trong đầu vào phải được xếp vào đúng 1 trong 3 danh sách: `tier1_items`, `tier2_items`, hoặc `tier3_items`.
"""


def build_analysis_user_prompt(
    items: list[tuple[ArticleRecord, ClassificationRecord]],
    *,
    max_chars: int = 36000,
) -> tuple[str, list[ArticleRecord]]:
    """Serialize classified articles into a bounded JSON prompt payload."""
    serialized: list[dict[str, Any]] = []
    included_articles: list[ArticleRecord] = []
    current_chars = 0

    for article, clf in items:
        snippet = (article.summary or article.content or "")[:750]
        entry = {
            "article_id": article.id,
            "source_name": article.source_name,
            "source_type": article.source_type,
            "published_at": article.published_at or "unknown",
            "url": article.original_url or article.normalized_url or "",
            "language": article.language,
            "title": article.title,
            "summary": snippet,
            "nlp_preliminary": {
                "category": clf.category,
                "secondary_categories": clf.secondary_categories,
                "sentiment_label": clf.sentiment_label,
                "sentiment_score": clf.sentiment_score,
                "confidence": clf.confidence,
                "assets_mentioned": clf.assets_mentioned,
                "note": "NLP sentiment is only a preliminary heuristic signal, NOT a trading conclusion.",
            },
        }
        entry_json = json.dumps(entry, ensure_ascii=False)
        if serialized and (current_chars + len(entry_json) > max_chars):
            break
        serialized.append(entry)
        included_articles.append(article)
        current_chars += len(entry_json)

    prompt = (
        f"Dưới đây là {len(serialized)} bài viết mới đã qua lọc trùng và phân loại sơ bộ.\n"
        "Hãy phân tích toàn bộ các bài viết này theo đúng quy tắc hệ thống và xuất JSON hợp lệ.\n\n"
        "INPUT_ARTICLES_JSON:\n"
        f"{json.dumps(serialized, ensure_ascii=False, indent=2)}"
    )
    return prompt, included_articles
