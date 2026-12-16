"""
에이스타워 한식뷔페(카카오채널 _xoxcxcxen) 급식 데이터 생성 서비스.

브라이언씨의 gbsa-cafeteria-menu 크롤러와 같은 역할이지만, 이 채널은 카카오 JSON API가
있어서 Playwright(브라우저 렌더링)가 필요 없다. 훨씬 가볍다.

동작:
  1) 카카오 채널 posts JSON API에서 최근 글을 가져온다.
  2) 끼니별로 분류: 석식 = 텍스트 글(메뉴 그대로), 중식 = 사진 글(첫 장이 '오늘의 메뉴' 인쇄판).
  3) 중식은 사진 주소를 보존하고 GEMINI_API_KEY가 설정된 경우 텍스트로도 변환한다.
  4) 기존 data/acetower.json과 병합(과거 날짜 보존)해 다시 저장한다.
     이미 중식 메뉴가 채워진 날짜는 Gemini를 다시 부르지 않는다(무료 할당량 절약).

출력 형식은 브라이언씨 archive.json과 동일해서, 지비 앱이 그대로 읽는다.

선택 환경변수: GEMINI_API_KEY (GitHub Actions Secrets에 등록)
"""

from __future__ import annotations
import time
import json
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests


CHANNEL_ID = "_xoxcxcxen"
LABEL = "에이스타워 한식뷔페"
KEY_NAME = "acetower"
POSTS_API = f"https://pf.kakao.com/rocket-web/web/profiles/{CHANNEL_ID}/posts?includePinnedPost=true"
CHANNEL_URL = f"https://pf.kakao.com/{CHANNEL_ID}/posts"
MOBILE_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) AppleWebKit/605.1.15 "
    "(KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
)

GEMINI_MODEL = "gemini-2.5-flash"  # gbsa-cafeteria-menu(브라이언씨)가 쓰는 것과 동일
GEMINI_SYSTEM = "당신은 한국 구내식당 메뉴판 이미지를 읽어 메뉴 항목만 정확히 추출하는 도우미입니다. 이미지에 없는 메뉴를 추측해서 지어내지 마세요."
GEMINI_PROMPT = (
    "이 이미지는 어느 구내식당의 '오늘의 메뉴' 한 끼 메뉴판입니다. 메뉴 항목들을 이미지에 적힌 그대로 정확히 뽑아 "
    'JSON으로만 답하세요. 형식: {"items":["항목1","항목2"]}. '
    "제목('오늘의 메뉴')과 안내 문구는 제외하고 음식/메뉴 항목만 넣으세요."
)

KST = timezone(timedelta(hours=9))
WEEKDAY_KR = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "acetower.json"


def parse_ymd(title: str, now: datetime):
    m = re.search(r"(\d{1,2})\s*월\s*(\d{1,2})\s*일", title or "")
    if not m:
        return None
    month, dom = int(m.group(1)), int(m.group(2))
    year = now.year
    if now.month == 1 and month == 12:
        year -= 1
    elif now.month == 12 and month == 1:
        year += 1
    return f"{year:04d}-{month:02d}-{dom:02d}"


def meal_type(title: str):
    if re.search(r"석식|저녁", title or ""):
        return "dinner"
    if re.search(r"중식|점심", title or ""):
        return "lunch"
    return None


def fetch_posts():
    r = requests.get(POSTS_API, headers={"User-Agent": MOBILE_UA, "Referer": CHANNEL_URL}, timeout=20)
    r.raise_for_status()
    return r.json().get("items", []) or []


def first_image_url(item):
    media = item.get("media") or []
    for m in media:
        if m.get("type") == "image":
            return m.get("large_url") or m.get("xlarge_url") or m.get("url") or m.get("medium_url")
    return media[0].get("large_url") if media else None


def text_items(item):
    parts = item.get("contents") or []
    text = "\n".join(p.get("v", "") for p in parts if p.get("t") == "text")
    return [s.strip() for s in text.splitlines() if s.strip()]





def _model_score(name: str) -> int:
    s = 0
    mm = re.search(r"(\d+)\.(\d+)", name)
    if mm:
        s += int(mm.group(1)) * 100 + int(mm.group(2)) * 10
    if name.endswith("flash"):
        s += 5
    if "latest" in name:
        s += 3
    if "lite" in name:
        s -= 2
    if "preview" in name or "exp" in name:
        s -= 30  # 안정 버전 우선
    return s


def candidate_models(client: "genai.Client"):
    """이 키로 쓸 수 있는 flash 계열 모델을 최신·안정 우선으로 정렬해 반환한다.
    (gemini-2.5-flash는 신규 계정에 막혀 있어, 하드코딩 대신 실제 가용 모델을 쓴다.)"""
    try:
        names = []
        for m in client.models.list():
            name = (getattr(m, "name", "") or "").split("/")[-1]
            acts = getattr(m, "supported_actions", None)
            low = name.lower()
            if not low.startswith("gemini-") or not ("flash" in low or "neon" in low) or any(
                token in low for token in ("vision","image","tts","audio","live","robotics","computer-use")):
                continue
            if acts and "generateContent" not in acts:
                continue
            names.append(name)
        names = sorted(set(names), key=_model_score, reverse=True)
        return names or [GEMINI_MODEL]
    except Exception as e:
        print(f"  모델 목록 조회 실패({type(e).__name__}) → 기본값 사용", file=sys.stderr)
        return [GEMINI_MODEL]


def gemini_ocr_items(image_url: str, client: "genai.Client"):
    # gbsa-cafeteria-menu(브라이언씨)와 동일하게 google-genai SDK로 호출한다.
    # 단, 이 키가 실제 쓸 수 있는 모델을 골라 404(신규 계정 차단)를 피한다.
    from google.genai import types
    if not image_url.startswith("https://k.kakaocdn.net/"):
        raise ValueError("메뉴판 주소 확인 필요")
    img = requests.get(image_url, allow_redirects=False,
                       headers={"User-Agent": MOBILE_UA, "Referer": "https://pf.kakao.com/"}, timeout=20)
    img.raise_for_status()
    if img.status_code != 200 or not img.content.startswith(b"\xff\xd8") or len(img.content)>8*1024*1024:
        raise ValueError("메뉴판 사진 확인 필요")
    config = types.GenerateContentConfig(
        system_instruction=GEMINI_SYSTEM,
        response_mime_type="application/json",
        temperature=0,
    )
    contents = [
        types.Part.from_bytes(data=img.content, mime_type="image/jpeg"),
        GEMINI_PROMPT,
    ]
    models = candidate_models(client)
    for attempt in range(3):
        name = models[attempt % len(models)]
        try:
            response = client.models.generate_content(model=name, contents=contents, config=config)
            items = json.loads(response.text or "{}").get("items")
            if not isinstance(items, list) or not 1 <= len(items) <= 60 or not all(
                isinstance(i,str) and 0 < len(i.strip()) <= 100 and not re.search(r"https?://|[<>]", i) for i in items):
                raise ValueError("빈 메뉴")
            print(f"중식 인식 완료 ({name})")
            return [i.strip() for i in items]
        except Exception as e:
            print(f"::warning::중식 인식 {attempt+1}/3 ({name}) {type(e).__name__}")
            if getattr(e, "code", None) in (401, 403) or attempt == 2:
                raise RuntimeError("중식 인식 실패") from None
            time.sleep(5 * (attempt + 1))


def load_existing():
    if not OUT_PATH.exists():
        return {}
    return json.loads(OUT_PATH.read_text(encoding="utf-8"))


def read_lunch(image):
    from google import genai
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY 미설정")
    with genai.Client(api_key=key, http_options={"timeout": 40000}) as client:
        return gemini_ocr_items(image, client)


def collect(now):
    today = now.date().isoformat()
    archive = load_existing()
    node = archive.setdefault(KEY_NAME, {"label": LABEL, "post_url": CHANNEL_URL, "days": {}})
    days = node["days"]
    day = days.get(today, {})
    groups = {g["group_name"]: g["items"] for g in day.get("lunch_groups", []) if g.get("items")}
    minute = now.hour * 60 + now.minute
    required = {"중식"} if minute < 780 else {"중식", "석식"}
    have = set(groups)
    ocr = bool(os.environ.get("GEMINI_API_KEY","").strip())
    if day.get("lunch_photo") and not ocr:
        have.add("중식")
    if day.get("is_holiday") or required.issubset(have):
        print(f"{today} 수집 완료 또는 휴무. 추가 조회 생략")
        return 0

    seen, errors, changed = set(), [], False
    if ocr and day.get("lunch_photo") and "중식" not in have:
        seen.add("중식")
        try:
            groups["중식"] = read_lunch(day["lunch_photo"])
            changed = True
        except Exception as e:
            errors.append("중식")
            print(f"::error::저장된 메뉴판 인식 실패 ({type(e).__name__})")

    items = []
    for attempt in range(0 if required.issubset(have | seen) else 3):
        try:
            items = fetch_posts()
            if not isinstance(items, list) or not items:
                raise ValueError("게시글 없음")
            break
        except Exception as e:
            print(f"::warning::카카오 조회 {attempt+1}/3 {type(e).__name__}")
            if attempt == 2:
                print("::error::카카오 게시물 조회 실패")
                errors.append("카카오")
                items = []
                break
            time.sleep(3 * (attempt + 1))

    for post in items:
        title = post.get("title") or ""
        name = {"lunch":"중식", "dinner":"석식"}.get(meal_type(title))
        if not name or name in have or name in seen or parse_ymd(title, now) != today:
            continue
        if post.get("created_at") and datetime.fromtimestamp(int(post["created_at"])/1000, KST).date() != now.date():
            continue
        seen.add(name)
        try:
            values = text_items(post)
            if not values and name == "중식" and first_image_url(post):
                image = first_image_url(post).replace("http://","https://")
                if not image.startswith("https://k.kakaocdn.net/") or not str(post.get("id","")).isdigit():
                    raise ValueError("메뉴판 주소 확인 필요")
                day.update(lunch_photo=image, lunch_post_id=str(post["id"]))
                node["post_url"] = f"https://pf.kakao.com/{CHANNEL_ID}/{post['id']}"
                changed = True
                if not ocr:
                    print("중식 사진 주소 저장. 문자 인식 미설정")
                    continue
                values = read_lunch(image)
            if not values:
                raise ValueError("메뉴 없음")
            groups[name] = values
            node["post_url"] = (post.get("permalink") or CHANNEL_URL).replace("http://", "https://")
            changed = True
        except Exception as e:
            errors.append(name)
            print(f"::error::{today} {name} 게시물 처리 실패 ({type(e).__name__})")

    if changed:
        day.update(date=today, weekday_label=WEEKDAY_KR[now.weekday()], is_holiday=False,
                   holiday_name=None, lunch_groups=[{"group_name":n, "items":groups[n]}
                   for n in sorted(groups, key=lambda n: n != "중식")])
        days[today] = day
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        temp = OUT_PATH.with_suffix(".tmp")
        temp.write_text(json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(OUT_PATH)
    print(f"{today} 저장된 식사 {list(groups)}")
    for name, deadline in (("중식", 690), ("석식", 990)):
        if name == "중식" and day.get("lunch_photo"):
            continue
        if name not in groups and name not in errors and minute >= deadline and now.weekday() < 5:
            print(f"::warning::{today} {name} 미수집. 휴무 또는 게시 지연 확인 필요")
    return int(bool(errors))


if __name__ == "__main__":
    sys.exit(collect(datetime.now(KST)))
