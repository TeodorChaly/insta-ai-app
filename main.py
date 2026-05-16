import re
import os
import json
import asyncio
import base64
import httpx
from dotenv import load_dotenv
load_dotenv()
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import AsyncOpenAI

BASE       = "https://api.hikerapi.com/v2"
HIKER_BASE = "https://api.hikerapi.com"

import time
from collections import defaultdict

# ── OpenAI request logger ────────────────────────────────────────────────────
class OpenAILogger:
    def __init__(self):
        self.total = 0
        self.session_start = time.time()

    def log(self, model: str, prompt_tokens: int, completion_tokens: int, elapsed: float):
        self.total += 1
        total_tokens = prompt_tokens + completion_tokens
        print(
            f"\033[35m[OpenAI]\033[0m  "
            f"#{self.total:>4}  "
            f"\033[36m{model:<20}\033[0m  "
            f"prompt={prompt_tokens:>5}  compl={completion_tokens:>4}  "
            f"total={total_tokens:>5} tok  "
            f"{elapsed:.2f}s",
            flush=True,
        )

openai_logger = OpenAILogger()

# ── HikerAPI request counter ────────────────────────────────────────────────

class HikerCounter:
    def __init__(self):
        self._lock = asyncio.Lock() if False else None  # init after asyncio ready
        self.total = 0
        self.by_endpoint: dict[str, int] = defaultdict(int)
        self.session_start = time.time()

    def _short(self, url: str) -> str:
        # strip base, keep path only
        for base in (HIKER_BASE, BASE):
            if url.startswith(base):
                url = url[len(base):]
                break
        return url.split("?")[0]

    def hit(self, url: str, status: int):
        self.total += 1
        ep = self._short(url)
        self.by_endpoint[ep] += 1
        elapsed = time.time() - self.session_start
        bar = "█" * min(self.by_endpoint[ep], 30)
        print(
            f"\033[36m[HikerAPI]\033[0m  "
            f"#{self.total:>4}  "
            f"\033[{'32' if status==200 else '31'}m{status}\033[0m  "
            f"{ep:<35}  "
            f"hits={self.by_endpoint[ep]:>3}  {bar}  "
            f"(+{elapsed:.1f}s)",
            flush=True,
        )

    def snapshot(self) -> tuple[int, float]:
        """Call at search start — returns (total_so_far, timestamp)."""
        return (self.total, time.time())

    def print_search_total(self, snap: tuple[int, float], label: str = ""):
        count = self.total - snap[0]
        elapsed = time.time() - snap[1]
        tag = f" [{label}]" if label else ""
        print(
            f"\033[33m[HikerAPI]{tag} ── запросов для этого поиска: "
            f"\033[1m{count}\033[0m\033[33m  за {elapsed:.1f}s"
            f"  (всего за сессию: {self.total})\033[0m",
            flush=True,
        )

    def summary(self):
        print("\n\033[33m── HikerAPI session summary ──────────────────────\033[0m")
        for ep, cnt in sorted(self.by_endpoint.items(), key=lambda x: -x[1]):
            print(f"  {cnt:>4}x  {ep}")
        print(f"  {'─'*40}")
        print(f"  \033[1mTotal: {self.total} requests\033[0m in {time.time()-self.session_start:.1f}s")
        print("\033[33m──────────────────────────────────────────────────\033[0m\n")

hiker_counter = HikerCounter()
OPENAI_KEY   = os.getenv("OPENAI_API_KEY", "")
HIKER_TOKEN  = os.getenv("HIKER_API_TOKEN", "")

openai_client = AsyncOpenAI(api_key=OPENAI_KEY)


@asynccontextmanager
async def lifespan(app):
    os.makedirs("static", exist_ok=True)
    print("\033[32m[HikerAPI] counter active — watching all requests\033[0m")
    yield
    hiker_counter.summary()

app = FastAPI(title="Instagram Scanner", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")


def hiker_headers(token: str) -> dict:
    return {"x-access-key": token}


async def hiker_get(http: httpx.AsyncClient, url: str, token: str, **kwargs) -> httpx.Response:
    """Wrapper around http.get that counts and logs every HikerAPI call."""
    r = await http.get(url, headers=hiker_headers(token), **kwargs)
    hiker_counter.hit(url, r.status_code)
    return r


def extract_username(raw: str) -> str:
    raw = raw.strip().rstrip("/")
    m = re.search(r"instagram\.com/([^/?#@\s]+)", raw)
    return m.group(1) if m else raw.lstrip("@")


async def proxy_pic(http: httpx.AsyncClient, url: str) -> str | None:
    if not url:
        return None
    try:
        r = await http.get(url, follow_redirects=True, timeout=8)
        if r.status_code == 200:
            ct = r.headers.get("content-type", "image/jpeg").split(";")[0]
            return f"data:{ct};base64,{base64.b64encode(r.content).decode()}"
    except Exception:
        pass
    return None


async def analyze_genders(users: list[dict]) -> dict[str, dict]:
    if not users:
        return {}

    profiles_text = "\n".join(
        f'{i+1}. username="{u["username"]}"' + (f' full_name="{u["full_name"]}"' if u["full_name"] else "")
        for i, u in enumerate(users)
    )

    system = "You are a precise Instagram profile gender classifier. Always return valid JSON. Be decisive — use unknown only when truly impossible."

    prompt = f"""Classify each Instagram profile as female, male, commercial, or unknown based on username and full_name.

RULES:
▸ female — female names any language (Masha/Маша/Katya/Катя/Nastya/Алина/Sofia/Anna/Maria/Sara/Fatima/Layla/Elif...), username ends in -ova/-eva/-ina/-ka/-sha/-ya/-chka, beauty/flower/princess/darling words
▸ male — male names any language (Ivan/Иван/Alexey/Алексей/Artem/Артём/Ruslan/Руслан/Omar/Ahmed/Mehmet...), username ends in -ov/-ev/-sky, king/boss/bro/chief/sport/car/gaming words
▸ commercial — CLEARLY not a person: shop/store/studio/cafe/salon/agency/official(no personal name)/news/brand/club/school/market
▸ unknown — ONLY pure random unreadable strings (xZ9_k2m). If any name signal exists, use female/male.

CONFIDENCE: 85-100 clear name, 60-84 recognizable pattern, 35-59 weak signal, 10-34 almost no signal, 0 for commercial/unknown.

Profiles to classify:
{profiles_text}

Return JSON: {{"results": [{{"gender": "female|male|commercial|unknown", "confidence": 0-100, "reason": "max 8 words"}}]}}"""

    try:
        resp = await openai_client.chat.completions.create(
            model="o3",
            messages=[
                {"role": "user", "content": system + "\n\n" + prompt},
            ],
            response_format={"type": "json_object"},
        )
        raw = resp.choices[0].message.content
        parsed = json.loads(raw)
        items = parsed.get("results") or (parsed if isinstance(parsed, list) else list(parsed.values())[0])

        result = {}
        for i, u in enumerate(users):
            result[u["username"]] = items[i] if i < len(items) else {"gender": "unknown", "confidence": 0, "reason": ""}
        return result
    except Exception as e:
        return {u["username"]: {"gender": "unknown", "confidence": 0, "reason": str(e)[:60]} for u in users}


VISION_PROMPT = """Analyze this Instagram profile and return a JSON object with exactly these fields:
- hair_color: string (e.g. "blonde", "dark brown", "black", "red") or null if not visible
- age_apr: integer (approximate age) or null if cannot determine
- eyes_color: string (e.g. "blue", "brown", "green", "hazel") or null if not visible
- figure_type: string (e.g. "slim", "athletic", "curvy", "average") or null if not visible
- possible_interest: array of strings (e.g. ["travel","fitness","food"])
- is_account_commercial: boolean (true if brand/shop/business, false if personal)
- gender: "female" | "male" | "unknown"
- account_languages: array of language codes (e.g. ["ru","en"])

Image order: the FIRST image is the profile picture (avatar). The remaining images are posts from the user's feed.
Return ONLY valid JSON, no markdown."""


async def analyze_profile_vision(user: dict, sem: asyncio.Semaphore) -> dict:
    """Send profile pic + up to 4 post photos + bio + name to gpt-4.1-mini vision."""
    profile_pic = user.get("profile_pic") or ""
    photos      = user.get("photos") or []
    bio         = user.get("biography") or ""
    name        = user.get("full_name") or ""
    uname       = user.get("username") or ""

    # need at least profile pic or one post photo to proceed
    if not profile_pic and not photos:
        return {}

    content: list[dict] = []

    # image 1: profile picture (avatar)
    if profile_pic and profile_pic.startswith("data:"):
        content.append({
            "type": "image_url",
            "image_url": {"url": profile_pic, "detail": "low"},
        })

    # images 2-5: post photos
    for photo in photos[:4]:
        if photo and photo.startswith("data:"):
            content.append({
                "type": "image_url",
                "image_url": {"url": photo, "detail": "low"},
            })

    if not content:
        return {}

    # text context
    text_lines = []
    if uname: text_lines.append(f"Username: @{uname}")
    if name:  text_lines.append(f"Name: {name}")
    if bio:   text_lines.append(f"Bio: {bio}")
    text_lines.append("\n" + VISION_PROMPT)
    content.append({"type": "text", "text": "\n".join(text_lines)})

    t0 = time.time()
    try:
        async with sem:
            resp = await openai_client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": content}],
                response_format={"type": "json_object"},
                max_tokens=400,
            )
        elapsed = time.time() - t0
        usage = resp.usage
        openai_logger.log(
            "gpt-4.1-mini",
            usage.prompt_tokens,
            usage.completion_tokens,
            elapsed,
        )
        return json.loads(resp.choices[0].message.content)
    except Exception as e:
        elapsed = time.time() - t0
        print(f"\033[35m[OpenAI]\033[0m  \033[31mERROR\033[0m  gpt-4.1-mini  {e!s:.80}  {elapsed:.2f}s", flush=True)
        return {}


@app.get("/", response_class=HTMLResponse)
async def index():
    with open("templates/index.html", encoding="utf-8") as f:
        return f.read()


class ResolveRequest(BaseModel):
    username: str


class FeedRequest(BaseModel):
    user_id: str
    mode: str = "following"
    page_id: str = ""
    limit: int = 25


@app.post("/api/resolve")
async def resolve_user(data: ResolveRequest):
    _snap = hiker_counter.snapshot()
    username = extract_username(data.username)
    async with httpx.AsyncClient(timeout=20) as http:
        r = await hiker_get(http, f"{BASE}/user/by/username", HIKER_TOKEN,
                            params={"username": username})
    if r.status_code == 401:
        raise HTTPException(403, "Неверный токен HikerAPI")
    if r.status_code == 404:
        raise HTTPException(404, f"Пользователь @{username} не найден")
    if r.status_code != 200:
        raise HTTPException(r.status_code, f"Ошибка API: {r.text[:200]}")

    body = r.json()
    if "detail" in body:
        raise HTTPException(400, body["detail"])

    user = body.get("user") or body.get("response") or body
    hiker_counter.print_search_total(_snap, "resolve")
    return {
        "user_id":    str(user.get("pk") or user.get("id") or ""),
        "username":   user.get("username", username),
        "full_name":  user.get("full_name", ""),
        "is_private": user.get("is_private", False),
        "followers":  user.get("follower_count"),
        "following":  user.get("following_count"),
        "pic":        user.get("profile_pic_url_hd") or user.get("profile_pic_url") or "",
    }


@app.post("/api/feed")
async def get_feed(data: FeedRequest):
    _snap = hiker_counter.snapshot()
    if data.mode not in ("following", "followers"):
        raise HTTPException(400, "mode должен быть 'following' или 'followers'")

    limit = max(1, min(data.limit, 200))
    users_raw: list[dict] = []
    next_page_id = data.page_id

    async with httpx.AsyncClient(timeout=30) as http:
        while len(users_raw) < limit:
            params: dict = {"user_id": data.user_id}
            if next_page_id:
                params["page_id"] = next_page_id

            r = await hiker_get(http, f"{BASE}/user/{data.mode}", HIKER_TOKEN, params=params)

            if r.status_code == 401:
                raise HTTPException(403, "Неверный токен HikerAPI")
            if r.status_code != 200:
                raise HTTPException(r.status_code, f"Ошибка API: {r.text[:200]}")

            body = r.json()
            if "detail" in body:
                raise HTTPException(400, body["detail"])

            page_users = body.get("response", {}).get("users", [])
            users_raw.extend(page_users)
            next_page_id = body.get("next_page_id") or ""

            if not next_page_id or not page_users:
                break

    users_raw = users_raw[:limit]

    # Параллельно: аватарки + GPT анализ
    async with httpx.AsyncClient(follow_redirects=True, timeout=8) as http:
        async def build(u):
            pic_url = u.get("profile_pic_url_hd") or u.get("profile_pic_url") or ""
            pic = await proxy_pic(http, pic_url)
            return {
                "id":          str(u.get("pk") or u.get("id") or ""),
                "username":    u.get("username", ""),
                "full_name":   u.get("full_name", ""),
                "is_private":  u.get("is_private", False),
                "is_verified": u.get("is_verified", False),
                "profile_pic": pic,
            }

        users_built, gender_map = await asyncio.gather(
            asyncio.gather(*[build(u) for u in users_raw]),
            analyze_genders([
                {"username": u.get("username", ""), "full_name": u.get("full_name", "")}
                for u in users_raw
            ])
        )

    # Прикрепляем результат анализа к каждому пользователю
    users = []
    for u in users_built:
        g = gender_map.get(u["username"], {"gender": "unknown", "confidence": 0, "reason": ""})
        users.append({**u, "gender": g})

    hiker_counter.print_search_total(_snap, "feed")
    return {
        "users": users,
        "count": len(users),
    }


class SuggestedRequest(BaseModel):
    user_id: str
    limit: int = 25


@app.post("/api/suggested")
async def get_suggested(data: SuggestedRequest):
    _snap = hiker_counter.snapshot()
    async with httpx.AsyncClient(timeout=30) as http:
        r = await hiker_get(http, f"{BASE}/user/suggested/profiles", HIKER_TOKEN,
                            params={"user_id": data.user_id, "expand_suggestion": "false"})

    if r.status_code == 401:
        raise HTTPException(403, "Неверный токен HikerAPI")
    if r.status_code != 200:
        raise HTTPException(r.status_code, f"Ошибка API: {r.text[:200]}")

    body = r.json()
    if isinstance(body, dict) and "detail" in body:
        raise HTTPException(400, body["detail"])

    # HikerAPI may wrap results in various shapes — handle all
    if isinstance(body, list):
        users_raw = body
    else:
        inner = body.get("response") or body
        if isinstance(inner, list):
            users_raw = inner
        else:
            users_raw = (
                inner.get("suggested_users")
                or inner.get("users")
                or []
            )

    limit = max(1, min(data.limit, 200))
    users_raw = users_raw[:limit]

    # Each item may be {"user": {...}} or the user dict directly
    def unwrap(item: dict) -> dict:
        return item.get("user") or item

    async with httpx.AsyncClient(follow_redirects=True, timeout=8) as http:
        async def build(item):
            u = unwrap(item)
            pic_url = u.get("profile_pic_url_hd") or u.get("profile_pic_url") or ""
            pic = await proxy_pic(http, pic_url)
            return {
                "id":          str(u.get("pk") or u.get("id") or ""),
                "username":    u.get("username", ""),
                "full_name":   u.get("full_name", ""),
                "is_private":  u.get("is_private", False),
                "is_verified": u.get("is_verified", False),
                "profile_pic": pic,
            }

        users_built, gender_map = await asyncio.gather(
            asyncio.gather(*[build(item) for item in users_raw]),
            analyze_genders([
                {"username": unwrap(item).get("username", ""),
                 "full_name": unwrap(item).get("full_name", "")}
                for item in users_raw
            ])
        )

    users = []
    for u in users_built:
        g = gender_map.get(u["username"], {"gender": "unknown", "confidence": 0, "reason": ""})
        users.append({**u, "gender": g})

    hiker_counter.print_search_total(_snap, "suggested")
    return {"users": users, "count": len(users)}


# ── Deep feed helpers ───────────────────────────────────────────────────────

def _build_user_dict(uid: str, base_info: dict, profile: dict, about: dict,
                     skip_reason=None) -> dict:
    hd_info = profile.get("hd_profile_pic_url_info") or {}
    hd_url  = (hd_info.get("url") if isinstance(hd_info, dict) else str(hd_info or ""))
    return {
        "id":       str(base_info.get("pk") or base_info.get("id") or uid),
        "username": base_info.get("username", ""),
        "full_name": profile.get("full_name") or base_info.get("full_name", ""),
        "pic_url":  hd_url or base_info.get("profile_pic_url_hd") or base_info.get("profile_pic_url") or "",
        "country":          about.get("country") or "",
        "account_date":     about.get("date") or "",
        "former_usernames": str(about.get("former_usernames") or "0"),
        "biography":        profile.get("biography") or "",
        "city_name":        profile.get("city_name") or "",
        "is_private":       bool(profile.get("is_private",  base_info.get("is_private",  False))),
        "is_verified":      bool(profile.get("is_verified", base_info.get("is_verified", False))),
        "is_business":      bool(profile.get("is_business", False)),
        "direct_messaging": str(profile.get("direct_messaging") or ""),
        "follower_count":   profile.get("follower_count"),
        "following_count":  profile.get("following_count"),
        "media_count":      profile.get("media_count"),
        "has_highlight_reels": bool(profile.get("has_highlight_reels", False)),
        "account_type":     profile.get("account_type"),
        "skip_reason":      skip_reason,
        "gender":           {"gender": "unknown", "confidence": 0, "reason": ""},
    }


async def fetch_user_deep(
    http: httpx.AsyncClient,
    token: str,
    uid: str,
    base_info: dict,
    sem: asyncio.Semaphore,
    skip_followers: int = 10_000,
) -> dict:
    """
    1. Skip immediately if verified or private.
    2. Fetch /v2/user/by/id first.
    3. If follower_count > skip_followers — skip /v1/user/about but keep profile data.
    4. Otherwise fetch /v1/user/about too.
    """
    # ── early skip: verified / private ──────────────────────────────────────
    if base_info.get("is_verified") or base_info.get("is_private"):
        reason = "verified" if base_info.get("is_verified") else "private"
        pic_url = base_info.get("profile_pic_url_hd") or base_info.get("profile_pic_url") or ""
        return {
            "id":       str(base_info.get("pk") or base_info.get("id") or uid),
            "username": base_info.get("username", ""),
            "full_name": base_info.get("full_name", ""),
            "pic_url":  pic_url,
            "country": "", "account_date": "", "former_usernames": "0",
            "biography": "", "city_name": "",
            "is_private":  bool(base_info.get("is_private")),
            "is_verified": bool(base_info.get("is_verified")),
            "is_business": False, "direct_messaging": "",
            "follower_count": None, "following_count": None, "media_count": None,
            "has_highlight_reels": False, "account_type": None,
            "skip_reason": reason,
            "gender": {"gender": "unknown", "confidence": 0, "reason": ""},
        }

    # ── step 1: /v2/user/by/id ───────────────────────────────────────────────
    async with sem:
        byid_r = await hiker_get(http, f"{HIKER_BASE}/v2/user/by/id", token, params={"id": uid})

    profile: dict = {}
    if byid_r.status_code == 200:
        b = byid_r.json()
        profile = b.get("user") or b.get("response") or b or {}

    # ── step 2: check follower count ─────────────────────────────────────────
    follower_count = profile.get("follower_count")
    if skip_followers > 0 and follower_count is not None and follower_count > skip_followers:
        return _build_user_dict(uid, base_info, profile, about={},
                                skip_reason="followers")

    # ── step 3: /v1/user/about ───────────────────────────────────────────────
    async with sem:
        about_r = await hiker_get(http, f"{HIKER_BASE}/v1/user/about", token, params={"id": uid})

    about: dict = {}
    if about_r.status_code == 200:
        a = about_r.json()
        about = a if isinstance(a, dict) else {}

    return _build_user_dict(uid, base_info, profile, about, skip_reason=None)


class DeepFeedRequest(BaseModel):
    user_id: str
    mode: str = "following"
    limit: int = 25
    skip_followers: int = 10_000


@app.post("/api/deep-feed")
async def get_deep_feed(data: DeepFeedRequest):
    _snap = hiker_counter.snapshot()
    if data.mode not in ("following", "followers", "suggested"):
        raise HTTPException(400, "mode должен быть 'following', 'followers' или 'suggested'")

    limit = max(1, min(data.limit, 200))
    users_raw: list[dict] = []

    # ── fetch base list ──────────────────────────────────────────────────────
    if data.mode == "suggested":
        async with httpx.AsyncClient(timeout=30) as http:
            r = await hiker_get(http, f"{BASE}/user/suggested/profiles", HIKER_TOKEN,
                                params={"user_id": data.user_id, "expand_suggestion": "false"})
        if r.status_code == 401:
            raise HTTPException(403, "Неверный токен HikerAPI")
        if r.status_code != 200:
            raise HTTPException(r.status_code, f"Ошибка API: {r.text[:200]}")
        body = r.json()
        if isinstance(body, dict) and "detail" in body:
            raise HTTPException(400, body["detail"])
        inner = body if isinstance(body, list) else (body.get("response") or body)
        raw = inner if isinstance(inner, list) else (
            inner.get("suggested_users") or inner.get("users") or []
        )
        for item in raw:
            u = item.get("user") or item if isinstance(item, dict) else item
            users_raw.append(u)
        users_raw = users_raw[:limit]
    else:
        next_page_id = ""
        async with httpx.AsyncClient(timeout=30) as http:
            while len(users_raw) < limit:
                params: dict = {"user_id": data.user_id}
                if next_page_id:
                    params["page_id"] = next_page_id
                r = await hiker_get(http, f"{BASE}/user/{data.mode}", HIKER_TOKEN, params=params)
                if r.status_code == 401:
                    raise HTTPException(403, "Неверный токен HikerAPI")
                if r.status_code != 200:
                    raise HTTPException(r.status_code, f"Ошибка API: {r.text[:200]}")
                body = r.json()
                if "detail" in body:
                    raise HTTPException(400, body["detail"])
                page_users = body.get("response", {}).get("users", [])
                users_raw.extend(page_users)
                next_page_id = body.get("next_page_id") or ""
                if not next_page_id or not page_users:
                    break

        users_raw = users_raw[:limit]

    sem = asyncio.Semaphore(5)
    async with httpx.AsyncClient(follow_redirects=True, timeout=20) as http:
        deep_results = await asyncio.gather(*[
            fetch_user_deep(
                http, HIKER_TOKEN,
                str(u.get("pk") or u.get("id") or ""),
                u, sem,
                skip_followers=data.skip_followers,
            )
            for u in users_raw
        ])

        async def attach_pic(d: dict) -> dict:
            pic = await proxy_pic(http, d.pop("pic_url", ""))
            return {**d, "profile_pic": pic}

        users = list(await asyncio.gather(*[attach_pic(d) for d in deep_results]))

    hiker_counter.print_search_total(_snap, "deep-feed")
    return {"users": users, "count": len(users)}


class EliteFeedRequest(BaseModel):
    user_id: str
    mode: str = "following"
    limit: int = 25
    skip_followers: int = 10_000


async def fetch_user_elite(
    http: httpx.AsyncClient,
    token: str,
    uid: str,
    base_info: dict,
    sem: asyncio.Semaphore,
    skip_followers: int = 10_000,
) -> dict:
    """Like fetch_user_deep but always fetches /v1/user/about + up to 4 photos inline."""

    # ── early skip: verified / private ──────────────────────────────────────
    if base_info.get("is_verified") or base_info.get("is_private"):
        reason = "verified" if base_info.get("is_verified") else "private"
        pic_url = base_info.get("profile_pic_url_hd") or base_info.get("profile_pic_url") or ""
        return {
            "id": str(base_info.get("pk") or base_info.get("id") or uid),
            "username": base_info.get("username", ""),
            "full_name": base_info.get("full_name", ""),
            "pic_url": pic_url,
            "country": "", "account_date": "", "former_usernames": "0",
            "biography": "", "city_name": "",
            "is_private": bool(base_info.get("is_private")),
            "is_verified": bool(base_info.get("is_verified")),
            "is_business": False, "direct_messaging": "",
            "follower_count": None, "following_count": None, "media_count": None,
            "has_highlight_reels": False, "account_type": None,
            "skip_reason": reason,
            "gender": {"gender": "unknown", "confidence": 0, "reason": ""},
            "photo_urls": [],
        }

    # ── step 1: /v2/user/by/id ───────────────────────────────────────────────
    async with sem:
        byid_r = await hiker_get(http, f"{HIKER_BASE}/v2/user/by/id", token, params={"id": uid})
    profile: dict = {}
    if byid_r.status_code == 200:
        b = byid_r.json()
        profile = b.get("user") or b.get("response") or b or {}

    # ── step 2: follower threshold ───────────────────────────────────────────
    follower_count = profile.get("follower_count")
    if skip_followers > 0 and follower_count is not None and follower_count > skip_followers:
        d = _build_user_dict(uid, base_info, profile, {}, skip_reason="followers")
        d["photo_urls"] = []
        return d

    # ── step 3: /v1/user/about ───────────────────────────────────────────────
    async with sem:
        about_r = await hiker_get(http, f"{HIKER_BASE}/v1/user/about", token, params={"id": uid})
    about: dict = {}
    if about_r.status_code == 200:
        a = about_r.json()
        about = a if isinstance(a, dict) else {}

    # ── step 4: /gql/user/medias — 4 photos (skip if no media) ─────────────
    photo_urls: list[str] = []
    media_count = profile.get("media_count")
    if media_count is None or media_count > 0:
        async with sem:
            medias_r = await hiker_get(http, f"{HIKER_BASE}/gql/user/medias", token,
                                       params={"user_id": uid, "flat": "true"})
        if medias_r.status_code == 200:
            mbody = medias_r.json()
            if not (isinstance(mbody, dict) and "detail" in mbody):
                for item in _extract_media_items(mbody)[:4]:
                    url = _photo_url_from_item(item)
                    if url:
                        photo_urls.append(url)

    d = _build_user_dict(uid, base_info, profile, about, skip_reason=None)
    d["photo_urls"] = photo_urls
    return d


@app.post("/api/elite-feed")
async def get_elite_feed(data: EliteFeedRequest):
    _snap = hiker_counter.snapshot()
    if data.mode not in ("following", "followers", "suggested"):
        raise HTTPException(400, "mode должен быть 'following', 'followers' или 'suggested'")

    limit = max(1, min(data.limit, 200))

    # ── step 0: get TARGET user's about (location) ───────────────────────────
    async with httpx.AsyncClient(timeout=20) as http:
        target_about_r = await hiker_get(http, f"{HIKER_BASE}/v1/user/about", HIKER_TOKEN,
                                         params={"id": data.user_id})
    target_about: dict = {}
    if target_about_r.status_code == 200:
        ta = target_about_r.json()
        target_about = ta if isinstance(ta, dict) else {}

    # ── fetch base user list (same as deep-feed) ─────────────────────────────
    users_raw: list[dict] = []
    if data.mode == "suggested":
        async with httpx.AsyncClient(timeout=30) as http:
            r = await hiker_get(http, f"{BASE}/user/suggested/profiles", HIKER_TOKEN,
                                params={"user_id": data.user_id, "expand_suggestion": "false"})
        if r.status_code == 401:
            raise HTTPException(403, "Неверный токен HikerAPI")
        if r.status_code != 200:
            raise HTTPException(r.status_code, f"Ошибка API: {r.text[:200]}")
        body = r.json()
        inner = body if isinstance(body, list) else (body.get("response") or body)
        raw = inner if isinstance(inner, list) else (inner.get("suggested_users") or inner.get("users") or [])
        for item in raw:
            u = item.get("user") or item if isinstance(item, dict) else item
            users_raw.append(u)
        users_raw = users_raw[:limit]
    else:
        next_page_id = ""
        async with httpx.AsyncClient(timeout=30) as http:
            while len(users_raw) < limit:
                params: dict = {"user_id": data.user_id}
                if next_page_id:
                    params["page_id"] = next_page_id
                r = await hiker_get(http, f"{BASE}/user/{data.mode}", HIKER_TOKEN, params=params)
                if r.status_code == 401:
                    raise HTTPException(403, "Неверный токен HikerAPI")
                if r.status_code != 200:
                    raise HTTPException(r.status_code, f"Ошибка API: {r.text[:200]}")
                body = r.json()
                if "detail" in body:
                    raise HTTPException(400, body["detail"])
                page_users = body.get("response", {}).get("users", [])
                users_raw.extend(page_users)
                next_page_id = body.get("next_page_id") or ""
                if not next_page_id or not page_users:
                    break
        users_raw = users_raw[:limit]

    # ── deep scan each user + photos ─────────────────────────────────────────
    sem = asyncio.Semaphore(5)
    async with httpx.AsyncClient(follow_redirects=True, timeout=20) as http:
        elite_results = await asyncio.gather(*[
            fetch_user_elite(
                http, HIKER_TOKEN,
                str(u.get("pk") or u.get("id") or ""),
                u, sem,
                skip_followers=data.skip_followers,
            )
            for u in users_raw
        ])

        # proxy profile pic + photos concurrently
        async def attach_all(d: dict) -> dict:
            pic = await proxy_pic(http, d.pop("pic_url", ""))
            photo_urls = d.pop("photo_urls", [])
            photos = list(await asyncio.gather(*[proxy_pic(http, u) for u in photo_urls]))
            return {**d, "profile_pic": pic, "photos": [p for p in photos if p]}

        users = list(await asyncio.gather(*[attach_all(d) for d in elite_results]))

    hiker_counter.print_search_total(_snap, "elite-feed")

    # ── skip stats ───────────────────────────────────────────────────────────
    skip_counts: dict[str, int] = defaultdict(int)
    for u in users:
        reason = u.get("skip_reason") or "full"
        skip_counts[reason] += 1
    parts = "  ".join(f"{k}={v}" for k, v in sorted(skip_counts.items()))
    print(f"\033[36m[elite]\033[0m  профили: {parts}  (total={len(users)})", flush=True)

    # ── vision analysis via gpt-4.1-mini ────────────────────────────────────
    print(f"\033[35m[OpenAI]\033[0m  запускаем vision-анализ для {len(users)} профилей…", flush=True)
    oai_sem = asyncio.Semaphore(3)

    async def add_vision(u: dict) -> dict:
        if u.get("skip_reason") in ("verified", "private"):
            return {**u, "analysis": {}}
        analysis = await analyze_profile_vision(u, oai_sem)
        return {**u, "analysis": analysis}

    users = list(await asyncio.gather(*[add_vision(u) for u in users]))
    print(
        f"\033[35m[OpenAI]\033[0m  vision-анализ завершён: "
        f"\033[1m{openai_logger.total}\033[0m запросов к OpenAI за сессию",
        flush=True,
    )

    return {
        "users": users,
        "count": len(users),
        "target_about": target_about,
    }


class PhotosRequest(BaseModel):
    user_id: str


def _extract_media_items(body) -> list[dict]:
    """Pull the flat list of media items from any HikerAPI GQL response shape."""
    if isinstance(body, list):
        return body
    # Top-level "items" key (observed response format)
    if "items" in body:
        return body["items"] or []
    inner = body.get("response") or body
    if isinstance(inner, list):
        return inner
    if isinstance(inner, dict):
        if "items" in inner:
            return inner["items"] or []
        try:
            edges = (inner.get("data", {}).get("user", {})
                     .get("edge_owner_to_timeline_media", {})
                     .get("edges", []))
            if edges:
                return [e.get("node", e) for e in edges]
        except Exception:
            pass
        raw = inner.get("edges") or []
        return [e.get("node", e) if isinstance(e, dict) else e for e in raw]
    return []


def _photo_url_from_item(item: dict) -> str:
    """Extract the best photo URL from a media item."""
    # carousel: take first slide
    carousel = item.get("carousel_media")
    src = carousel[0] if carousel else item
    candidates = (src.get("image_versions2") or {}).get("candidates") or []
    if candidates:
        # prefer a mid-size candidate (~750px) to avoid huge HD images
        for c in candidates:
            if c.get("width", 9999) <= 1080:
                return c.get("url", "")
        return candidates[0].get("url", "")
    # fallback keys
    return (item.get("display_url") or item.get("thumbnail_url")
            or item.get("thumbnail_src") or "")


@app.post("/api/user-photos")
async def get_user_photos(data: PhotosRequest):
    async with httpx.AsyncClient(timeout=20) as http:
        r = await hiker_get(http, f"{HIKER_BASE}/gql/user/medias", HIKER_TOKEN,
                            params={"user_id": data.user_id, "flat": "true"})

    if r.status_code == 401:
        raise HTTPException(403, "Неверный токен HikerAPI")
    if r.status_code != 200:
        raise HTTPException(r.status_code, f"Ошибка API: {r.text[:200]}")

    body = r.json()
    if isinstance(body, dict) and "detail" in body:
        raise HTTPException(400, body["detail"])

    items = _extract_media_items(body)
    photo_urls = []
    for item in items[:3]:
        url = _photo_url_from_item(item)
        if url:
            photo_urls.append(url)

    async with httpx.AsyncClient(follow_redirects=True, timeout=10) as http:
        proxied = await asyncio.gather(*[proxy_pic(http, url) for url in photo_urls])

    return {"photos": [p for p in proxied if p]}


# ── Test data cache ───────────────────────────────────────────────────────────
TEST_DATA_DIR    = os.path.join(os.path.dirname(__file__), "test_data")
VALID_SECTIONS   = {"basic", "premium", "elite", "elite-plus"}

class SaveResultsRequest(BaseModel):
    users: list
    meta: dict = {}
    section: str = "basic"

@app.post("/api/save-results")
async def save_results(data: SaveResultsRequest):
    section = data.section if data.section in VALID_SECTIONS else "basic"
    os.makedirs(TEST_DATA_DIR, exist_ok=True)
    path = os.path.join(TEST_DATA_DIR, f"{section}.json")
    payload = {"meta": data.meta, "users": data.users}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return {"saved": len(data.users), "section": section}

@app.get("/api/load-results/{section}")
async def load_results(section: str):
    if section not in VALID_SECTIONS:
        raise HTTPException(400, "Неизвестный раздел")
    path = os.path.join(TEST_DATA_DIR, f"{section}.json")
    if not os.path.exists(path):
        raise HTTPException(404, f"Нет сохранённых данных для раздела «{section}»")
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload

@app.get("/api/saved-sections")
async def saved_sections():
    result = {}
    for s in VALID_SECTIONS:
        path = os.path.join(TEST_DATA_DIR, f"{s}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                meta = json.load(f).get("meta", {})
            result[s] = {"savedAt": meta.get("savedAt"), "count": meta.get("count", 0)}
    return result
