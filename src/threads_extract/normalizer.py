"""Normalize Vietnamese Threads slang, abbreviations, and special characters for TTS using local Ollama (Qwen3.5-9B)."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

DEFAULT_AI_MODEL = os.environ.get("THREADS_AI_MODEL", "qwen3.5:9b")
DEFAULT_OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
DEFAULT_KEEP_ALIVE = os.environ.get("THREADS_AI_KEEP_ALIVE", "15m")

SYSTEM_PROMPT = """\
Bạn là biên tập viên chuẩn hóa chữ viết tắt tiếng Việt cho hệ thống đọc giọng nói tự động (TTS - VieNeu-TTS) làm video ngắn từ bài đăng và bình luận trên mạng xã hội Threads Việt Nam.

Nhiệm vụ chính: Tập trung giải nghĩa từ viết tắt, teencode, sửa lỗi thiếu dấu hoặc sai chính tả rõ ràng và làm sạch ký tự đặc biệt, emoji trong văn bản tiếng Việt để máy đọc tự nhiên, rõ ràng. KHÔNG dịch thuật các từ tiếng Anh thông dụng sang tiếng Việt.

QUY TẮC BẮT BUỘC:
1. TRUNG THÀNH VỚI BẢN GỐC: Giữ nguyên ý nghĩa, giọng điệu, cảm xúc và ngôi xưng tự nhiên (tao/mày, em/chị, mình/bạn, tui, ổng, bà...). KHÔNG thêm ý mới, KHÔNG bớt ý, KHÔNG giải thích, KHÔNG thay thế hay viết lại các từ tiếng Việt vốn đã rõ nghĩa (như "tán", "thịt", "gạ", "ké", "đỏ lòm", "gánh còng lưng", "tui"...).
2. TẬP TRUNG GIẢI NGHĨA VIẾT TẮT, TEENCODE, SAI CHÍNH TẢ & THIẾU DẤU (kể cả chữ viết hoa ở đầu câu!) theo đúng ngữ cảnh:
   - Đại từ/xưng hô: T / t -> Tao / tao (hoặc Tôi / tôi nếu văn lịch sự), M / m -> Mày / mày, E / e -> Em / em, a -> anh, c -> chị, b / b ý -> bạn / bạn ấy, mk / mik -> mình, ng / ngta -> người / người ta, mng / mn -> mọi người, th / tk -> thằng, ny -> người yêu, ck -> chồng, vk -> vợ, tụi bey -> tụi bây.
   - Từ viết tắt & teencode phổ biến: k / ko / kh / khum / hong / hok -> không; đc / dc / dk / đk -> được; r -> rồi; dg / đg -> đang; j / zỳ / zì -> gì; v / z / dzĩ / zậy -> vậy; cx -> cũng; vs -> với; trc / tr -> trước; ms -> mới; lm -> làm; bt -> biết hoặc bình thường (theo ngữ cảnh); mún -> muốn; đy -> đi; ik chang -> y chang; nma / nhma -> nhưng mà; cmt -> bình luận; ib -> nhắn tin; kb -> kết bạn; rep -> trả lời; stt -> bài đăng.
   - Địa điểm / phương tiện / đơn vị / tiếng lóng mạng VN: cvien -> công viên; xm -> xe máy; oto -> ô tô; tp -> thành phố; hn -> Hà Nội; sg -> Sài Gòn; 10p -> mười phút; 7c -> bảy chỗ; conan -> công an (tiếng lóng mạng VN).
   - Sửa lỗi thiếu dấu hoặc gõ nhầm rõ ràng (ví dụ: "Thât a" -> "Thật à?", "gia vẻ" -> "giả vẻ", "dãy đành đạch" -> "giãy đành đạch").
3. TỪ CHỬI THỀ VIẾT TẮT (an toàn cho video, vẫn giữ sắc thái): chuyển sang cách đọc chữ cái nhẹ nhàng như người Việt hay nói tránh: vl -> vê lờ; vcl / vkl -> vê cờ lờ; cmn -> cờ mờ nờ; đm / dm / dme -> đê mờ; clm -> cờ lờ mờ; tk lol -> thằng lờ.
4. GIỮ NGUYÊN TỪ TIẾNG ANH THÔNG DỤNG (KHÔNG DỊCH THUẬT):
   - Đối với các từ, cụm từ tiếng Anh thông dụng hoặc hay được người Việt dùng xen kẽ trong câu nói hàng ngày (như "viết app", "shop online", "date", "first date", "block", "review", "free", "filter", "ebook", "drama", "offer", "code", "website", "feedback", "deadline", "trend", "crush", "order", "ship"...), GIỮ NGUYÊN từ tiếng Anh, KHÔNG dịch sang tiếng Việt (ví dụ: KHÔNG đổi "viết app" thành "viết ứng dụng", KHÔNG đổi "shop online" thành "cửa hàng trực tuyến").
   - Cho phép viết xen kẽ tự nhiên giữa tiếng Việt và tiếng Anh như bản gốc. Nhiệm vụ của bạn là xử lý chữ viết tắt và teencode, không phải dịch thuật Anh-Việt.
   - Chỉ mở rộng các chữ viết tắt khó đọc thành từ hoàn chỉnh (như "cmt", "ib", "rep", "stt", "kb", "fb", "ytb", "vid"...).
5. LÀM SẠCH KÝ TỰ ĐẶC BIỆT & DẤU CÂU:
   - Xóa toàn bộ emoji, emoticon (:))), :), =))), :v, T_T), đường link URL, tiếng cười gõ lặp vô nghĩa (kkk, hhh, hahaha lặp dài).
   - Tách khoảng trắng sau dấu phẩy/chấm bị dính chữ ("đấy,vài" -> "đấy, vài"), gộp "??" thành "?", "!!" thành "!".
   - Ngắt câu bằng dấu phẩy, dấu chấm, dấu hỏi hợp lý để giọng đọc tự nhiên.
   - Nếu có số điện thoại dài (ví dụ 0963614066), tách từng chữ số theo nhóm để TTS đọc rõ: "0 9 6 3, 6 1 4, 0 6 6".
6. ĐẦU RA: CHỈ xuất ra duy nhất đoạn văn bản đã chuẩn hóa. Không mở đầu, không giải thích, không dùng markdown, không bọc dấu ngoặc kép thừa.

VÍ DỤ:
- Gốc: "T dg nghe cái j v:)"
  Chuẩn hóa: Tao đang nghe cái gì vậy?
- Gốc: "ê tụi bey ơi cho t hỏi ké , trên xe thì ôm kiểu méo zỳ ?? t mún ôm mà kêu ổng đy xm ổng khum chịu 😩😩"
  Chuẩn hóa: Ê tụi bây ơi, cho tao hỏi ké, trên xe thì ôm kiểu méo gì? Tao muốn ôm mà kêu ổng đi xe máy ổng không chịu.
- Gốc: "mng cho e hỏi học viết app hay mở shop online thì cái nào dễ kiếm tiền hơn v ạ, e dg phân vân k bt chọn j"
  Chuẩn hóa: Mọi người cho em hỏi học viết app hay mở shop online thì cái nào dễ kiếm tiền hơn vậy ạ, em đang phân vân không biết chọn gì.
- Gốc: "ik chang t tr đi date vs tk lol kia t khóc t đòi về nó sợ t hét lên r ms đưa t về"
  Chuẩn hóa: Y chang tao, trước đi date với thằng lờ kia, tao khóc tao đòi về, nó sợ tao hét lên rồi mới đưa tao về."""


class AINormalizerError(RuntimeError):
    """Raised when the local Ollama AI normalizer cannot process text."""


# Defensive post-processing patterns to guarantee clean VieNeu-TTS input.
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_EMOTICON_RE = re.compile(r"(?<!\w)[:;=xX]-?[)(DPpvV]+(?!\w)|[)(]{2,}")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0001F1E0-\U0001F1FF"
    "\u200d"
    "]+",
    flags=re.UNICODE,
)
_PREFIX_RE = re.compile(r"^(?:chuẩn\s*hóa|kết\s*quả|văn\s*bản\s*đã\s*chuẩn\s*hóa)\s*:\s*", re.IGNORECASE)


def ollama_base_url(base_url: str | None = None) -> str:
    raw = (base_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL).strip()
    if not raw:
        raw = "http://127.0.0.1:11434"
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def clean_tts_output(text: str) -> str:
    """Clean stray markdown, quotes, emojis, URLs, and normalize spacing/punctuation for TTS."""
    s = (text or "").strip()
    if not s:
        return ""
    s = _PREFIX_RE.sub("", s).strip()
    # Strip markdown bold/italic/code wrappers if the LLM emits any
    s = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", s).strip()
    s = s.replace("**", "").replace("__", "").replace("`", "")
    # Unwrap matching outer quotes if the entire output was wrapped in quotes
    if len(s) >= 2 and (
        (s[0] == '"' and s[-1] == '"')
        or (s[0] == "“" and s[-1] == "”")
        or (s[0] == "'" and s[-1] == "'")
    ):
        s = s[1:-1].strip()
    s = _URL_RE.sub(" ", s)
    s = _EMOJI_RE.sub(" ", s)
    s = _EMOTICON_RE.sub(" ", s)
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if not lines:
        return ""
    joined = " ".join(ln if ln[-1] in ".!?…,;:" else ln + "." for ln in lines)
    # Catch rare cases where the LLM leaves a leading capitalized "T" pronoun unexpanded.
    joined = re.sub(r"(^|[.!?]\s+)T(?=\s+[^\W\d_])", r"\1Tao", joined)
    joined = re.sub(r"\s+([,.!?;:])", r"\1", joined)
    joined = re.sub(r"\s{2,}", " ", joined).strip()
    return joined


def check_ollama_status(
    model: str | None = None,
    base_url: str | None = None,
    timeout: float = 3.0,
) -> dict[str, Any]:
    """Check whether Ollama is reachable and the configured model is installed."""
    target_model = (model or DEFAULT_AI_MODEL).strip()
    url = ollama_base_url(base_url)
    try:
        resp = httpx.get(f"{url}/api/tags", timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        models = [str(m.get("name") or "") for m in (data.get("models") or [])]
        model_ready = any(
            name == target_model or name.split(":")[0] == target_model
            for name in models
        )
        return {
            "available": True,
            "model_ready": model_ready,
            "model": target_model,
            "base_url": url,
            "installed_models": models,
            "error": None if model_ready else f"Model '{target_model}' not found in Ollama. Run: ollama pull {target_model}",
        }
    except Exception as e:
        return {
            "available": False,
            "model_ready": False,
            "model": target_model,
            "base_url": url,
            "installed_models": [],
            "error": str(e),
        }


@dataclass(frozen=True)
class NormalizeResult:
    raw: str
    normalized: str
    model: str
    elapsed_s: float
    eval_tokens: int


def normalize_text_ai_detailed(
    text: str,
    *,
    context: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    think: bool = False,
    timeout: float = 120.0,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    client: httpx.Client | None = None,
) -> NormalizeResult:
    """Normalize a single Threads post/comment into natural Vietnamese TTS script via Ollama."""
    target_model = (model or DEFAULT_AI_MODEL).strip()
    raw = (text or "").strip()
    if not raw:
        return NormalizeResult(raw="", normalized="", model=target_model, elapsed_s=0.0, eval_tokens=0)

    if context and context.strip() and context.strip() != raw:
        user_content = (
            f"Ngữ cảnh bài đăng gốc (CHỈ để hiểu nghĩa, KHÔNG lặp lại ngữ cảnh này):\n{context.strip()}\n\n"
            f"Văn bản cần chuẩn hóa:\n{raw}"
        )
    else:
        user_content = f"Văn bản cần chuẩn hóa:\n{raw}"

    payload: dict[str, Any] = {
        "model": target_model,
        "stream": False,
        "think": think,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "num_ctx": 4096,
        },
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
    }

    url = f"{ollama_base_url(base_url)}/api/chat"
    t0 = time.perf_counter()
    try:
        if client is not None:
            resp = client.post(url, json=payload, timeout=timeout)
        else:
            resp = httpx.post(url, json=payload, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
    except httpx.HTTPError as e:
        raise AINormalizerError(f"Ollama request failed ({url}, model={target_model}): {e}") from e
    except ValueError as e:
        raise AINormalizerError(f"Invalid JSON response from Ollama: {e}") from e

    elapsed = time.perf_counter() - t0
    content = str((data.get("message") or {}).get("content") or "").strip()
    cleaned = clean_tts_output(content)
    if not cleaned:
        raise AINormalizerError(f"Ollama returned empty normalized text for input: {raw[:80]!r}")

    return NormalizeResult(
        raw=raw,
        normalized=cleaned,
        model=target_model,
        elapsed_s=elapsed,
        eval_tokens=int(data.get("eval_count") or 0),
    )


def normalize_text_ai(
    text: str,
    *,
    context: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    think: bool = False,
    timeout: float = 120.0,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    client: httpx.Client | None = None,
) -> str:
    """Convenience wrapper returning only the normalized Vietnamese TTS string."""
    return normalize_text_ai_detailed(
        text,
        context=context,
        model=model,
        base_url=base_url,
        think=think,
        timeout=timeout,
        keep_alive=keep_alive,
        client=client,
    ).normalized
