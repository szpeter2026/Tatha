"""
V1 认证：从请求头取 token，支持多认证源：
  1. Supabase JWT（优先，用于 DemoPPI 免费版联动）
  2. 量子认证服务（远程校验）
  3. Stub 模式（开发/演示用，任意 token 视为 free 档）

与 DemoPPI（Supabase Auth）联动：Supabase 签发的 JWT 可直接用于 Tatha API 调用。
"""
import os
import re
import json
import time
import base64
from dataclasses import dataclass
from typing import Literal, Callable

from fastapi import Header, HTTPException

Tier = Literal["free", "basic", "pro"]


@dataclass
class AuthContext:
    """请求上下文中的用户身份与档位，供业务与配额使用。"""
    user_id: str
    tier: Tier


def _decode_base64url(data: str) -> bytes:
    """Base64URL 解码（处理 padding）"""
    data = data + "=" * (4 - len(data) % 4)
    return base64.urlsafe_b64decode(data)


def _verify_supabase_jwt(token: str) -> AuthContext | None:
    """
    验证 Supabase 签发的 JWT token。
    
    验证逻辑（V1 轻量级）：
    1. 解析 Header、Payload（不验证签名，仅做格式校验 + exp 过期检查）
    2. 检查 exp 是否过期
    3. 提取 user_id
    
    注意：生产环境应通过 Supabase 公钥验证签名。
    完整签名验证参考：https://supabase.com/docs/guides/auth/jwt
    """
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None
        
        # 解析 header 和 payload
        header = json.loads(_decode_base64url(parts[0]).decode("utf-8"))
        payload = json.loads(_decode_base64url(parts[1]).decode("utf-8"))
        
        # 检查算法
        if header.get("alg") not in ("HS256", "RS256"):
            return None
        
        # 检查过期时间
        exp = payload.get("exp")
        if exp and exp < time.time():
            return None  # token 已过期
        
        # 获取 user_id（Supabase 存在 sub 字段）
        user_id = payload.get("sub") or payload.get("user_id")
        if not user_id:
            return None
        
        # 获取档位（从自定义 claim 或 DB 查询，当前默认 free）
        # TODO: V2 从 Supabase user_metadata 或 Tatha DB 读取档位
        tier: Tier = "free"
        tier_raw = payload.get("tier") or (payload.get("app_metadata") or {}).get("tier")
        if tier_raw in ("basic", "pro"):
            tier = tier_raw
        
        return AuthContext(user_id=str(user_id), tier=tier)
        
    except Exception:
        return None


def get_bearer_token(
    authorization: str | None = Header(None, alias="Authorization")
) -> str | None:
    """从请求头取出 Bearer token；无头或格式不对返回 None。"""
    if not authorization or not isinstance(authorization, str):
        return None
    auth = authorization.strip()
    if not auth.lower().startswith("bearer "):
        return None
    token = auth[7:].strip()
    return token if token else None


def _verify_token_stub(token: str) -> AuthContext:
    """Stub：任意非空 token 视为 free 档，user_id 由 token 派生。"""
    safe = re.sub(r"[^a-zA-Z0-9\-]", "", token[:32]) or "anon"
    return AuthContext(user_id=f"stub-{safe}", tier="free")


def _verify_token_remote(token: str) -> AuthContext | None:
    """调用量子认证服务校验 token；失败或非 200 返回 None。"""
    url = os.environ.get("QUANTUM_AUTH_URL", "").strip()
    if not url:
        return None
    try:
        import urllib.request
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {token}"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                return None
            data = json.loads(resp.read().decode())
            user_id = data.get("user_id")
            tier_raw = (data.get("tier") or "free").lower()
            tier: Tier = "free" if tier_raw not in ("basic", "pro") else tier_raw
            if not user_id:
                return None
            return AuthContext(user_id=str(user_id), tier=tier)
    except Exception:
        return None


def verify_token(token: str) -> AuthContext | None:
    """
    校验 token，按优先级：
    1. Supabase JWT（本地验证，最快）
    2. 远程量子认证服务
    3. Stub 模式（未配置远程或验证失败）
    """
    # 优先尝试 Supabase JWT 本地验证
    ctx = _verify_supabase_jwt(token)
    if ctx is not None:
        return ctx
    
    # 尝试远程认证
    ctx = _verify_token_remote(token)
    if ctx is not None:
        return ctx
    
    # Stub 模式（开发/演示用）
    if os.environ.get("TATHA_AUTH_STUB", "true").lower() == "true":
        return _verify_token_stub(token)
    
    return None


def get_auth(
    authorization: str | None = Header(None, alias="Authorization")
) -> AuthContext:
    """
    依赖项：从请求头取 token，校验后返回 AuthContext；无 token 或校验失败抛出 401。
    用于需要鉴权的路由：/v1/ask、/v1/jobs/match、/v1/documents/convert、/v1/rag/query。
    """
    token = get_bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=401, detail="missing or invalid authorization")
    ctx = verify_token(token)
    if ctx is None:
        raise HTTPException(status_code=401, detail="invalid or expired token")
    return ctx
