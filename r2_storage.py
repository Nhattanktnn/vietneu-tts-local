from __future__ import annotations

import datetime
import hashlib
import hmac
import ssl
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any


def _ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()
    try:
        import certifi

        ctx.load_verify_locations(cafile=certifi.where())
    except Exception:
        pass
    return ctx


def _hmac_sha256(key: bytes, msg: str) -> bytes:
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()


def _signing_key(secret_key: str, date_stamp: str, region: str = "auto", service: str = "s3") -> bytes:
    k_date = _hmac_sha256(("AWS4" + secret_key).encode("utf-8"), date_stamp)
    k_region = _hmac_sha256(k_date, region)
    k_service = _hmac_sha256(k_region, service)
    return _hmac_sha256(k_service, "aws4_request")


def _encode_s3_path(path: str) -> str:
    return "/".join(urllib.parse.quote(seg, safe="-_.~") for seg in path.split("/"))


class R2StorageClient:
    """Zero-dependency Cloudflare R2 client using AWS Signature Version 4 (stdlib only)."""

    def __init__(
        self,
        *,
        account_id: str = "",
        endpoint: str = "",
        bucket: str = "",
        access_key_id: str = "",
        secret_access_key: str = "",
        prefix: str = "vietneu-voices",
        timeout: int = 120,
    ) -> None:
        self.account_id = account_id.strip()
        raw_endpoint = endpoint.strip().rstrip("/")
        if not raw_endpoint and self.account_id:
            raw_endpoint = f"https://{self.account_id}.r2.cloudflarestorage.com"
        if raw_endpoint and not raw_endpoint.startswith(("http://", "https://")):
            raw_endpoint = "https://" + raw_endpoint
        self.endpoint = raw_endpoint
        self.bucket = bucket.strip().strip("/")
        self.access_key_id = access_key_id.strip()
        self.secret_access_key = secret_access_key.strip()
        self.prefix = prefix.strip().strip("/")
        self.timeout = int(timeout)

    @classmethod
    def from_settings(cls, settings: dict[str, Any]) -> "R2StorageClient":
        import os

        return cls(
            account_id=str(os.environ.get("VIENEU_R2_ACCOUNT_ID") or settings.get("r2_account_id") or ""),
            endpoint=str(os.environ.get("VIENEU_R2_ENDPOINT") or settings.get("r2_endpoint") or ""),
            bucket=str(os.environ.get("VIENEU_R2_BUCKET") or settings.get("r2_bucket") or ""),
            access_key_id=str(os.environ.get("VIENEU_R2_ACCESS_KEY_ID") or settings.get("r2_access_key_id") or ""),
            secret_access_key=str(
                os.environ.get("VIENEU_R2_SECRET_ACCESS_KEY") or settings.get("r2_secret_access_key") or ""
            ),
            prefix=str(os.environ.get("VIENEU_R2_PREFIX") or settings.get("r2_prefix") or "vietneu-voices"),
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.endpoint and self.bucket and self.access_key_id and self.secret_access_key)

    def full_key(self, rel_key: str) -> str:
        clean = rel_key.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def _signed_request(
        self,
        method: str,
        key: str = "",
        *,
        query: dict[str, str] | None = None,
        body: bytes | None = None,
        content_type: str | None = None,
    ) -> tuple[int, bytes, dict[str, str]]:
        if not self.is_configured:
            raise ValueError("Chưa cấu hình đầy đủ thông tin Cloudflare R2 (Account ID/Endpoint, Bucket, Access Key, Secret Key).")

        parsed = urllib.parse.urlparse(self.endpoint)
        host = parsed.netloc
        clean_key = key.lstrip("/")
        raw_path = f"/{self.bucket}/{clean_key}" if clean_key else f"/{self.bucket}"
        canonical_uri = _encode_s3_path(raw_path)

        query_items = sorted((k, v) for k, v in (query or {}).items())
        canonical_querystring = "&".join(
            f"{urllib.parse.quote(k, safe='-_.~')}={urllib.parse.quote(str(v), safe='-_.~')}"
            for k, v in query_items
        )

        payload = body if body is not None else b""
        payload_hash = hashlib.sha256(payload).hexdigest()

        now = datetime.datetime.now(datetime.timezone.utc)
        amz_date = now.strftime("%Y%m%dT%H%M%SZ")
        date_stamp = now.strftime("%Y%m%d")

        headers: dict[str, str] = {
            "host": host,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
        }
        if content_type:
            headers["content-type"] = content_type

        signed_header_names = sorted(headers.keys())
        canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in signed_header_names)
        signed_headers = ";".join(signed_header_names)

        canonical_request = "\n".join(
            [
                method.upper(),
                canonical_uri,
                canonical_querystring,
                canonical_headers,
                signed_headers,
                payload_hash,
            ]
        )

        credential_scope = f"{date_stamp}/auto/s3/aws4_request"
        string_to_sign = "\n".join(
            [
                "AWS4-HMAC-SHA256",
                amz_date,
                credential_scope,
                hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
            ]
        )

        sig_key = _signing_key(self.secret_access_key, date_stamp, "auto", "s3")
        signature = hmac.new(sig_key, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
        authorization = (
            f"AWS4-HMAC-SHA256 Credential={self.access_key_id}/{credential_scope}, "
            f"SignedHeaders={signed_headers}, Signature={signature}"
        )

        url = f"{self.endpoint}{canonical_uri}"
        if canonical_querystring:
            url += f"?{canonical_querystring}"

        req_headers = {
            "Authorization": authorization,
            "x-amz-content-sha256": payload_hash,
            "x-amz-date": amz_date,
            "User-Agent": "VieNeu-TTS-Local-Pro/6.3",
        }
        if content_type:
            req_headers["Content-Type"] = content_type
        if body is not None:
            req_headers["Content-Length"] = str(len(payload))

        req = urllib.request.Request(
            url,
            data=payload if method.upper() in ("PUT", "POST") else None,
            headers=req_headers,
            method=method.upper(),
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=_ssl_context()) as resp:
                return resp.status, resp.read(), dict(resp.headers.items())
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="ignore")[:400]
            except Exception:
                pass
            raise RuntimeError(f"R2 HTTP {exc.code}: {err_body or exc.reason}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Không kết nối được tới R2: {exc.reason}") from exc

    def test_connection(self) -> dict[str, Any]:
        status, body, _ = self._signed_request(
            "GET",
            "",
            query={"list-type": "2", "max-keys": "1", "prefix": self.prefix + "/" if self.prefix else ""},
        )
        return {"ok": 200 <= status < 300, "bucket": self.bucket, "endpoint": self.endpoint, "prefix": self.prefix}

    def put_bytes(self, rel_key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        key = self.full_key(rel_key)
        self._signed_request("PUT", key, body=data, content_type=content_type)
        return key

    def put_file(self, rel_key: str, file_path: str | Path, content_type: str = "application/octet-stream") -> str:
        data = Path(file_path).read_bytes()
        return self.put_bytes(rel_key, data, content_type=content_type)

    def get_bytes(self, rel_key_or_full: str, *, is_full_key: bool = False) -> bytes:
        key = rel_key_or_full.lstrip("/") if is_full_key else self.full_key(rel_key_or_full)
        _status, data, _ = self._signed_request("GET", key)
        return data

    def delete_object(self, rel_key_or_full: str, *, is_full_key: bool = False) -> None:
        key = rel_key_or_full.lstrip("/") if is_full_key else self.full_key(rel_key_or_full)
        self._signed_request("DELETE", key)

    def list_objects(self, sub_prefix: str = "") -> list[dict[str, Any]]:
        full_prefix = self.full_key(sub_prefix) if sub_prefix else (self.prefix + "/" if self.prefix else "")
        items: list[dict[str, Any]] = []
        token: str | None = None
        while True:
            q: dict[str, str] = {"list-type": "2", "prefix": full_prefix}
            if token:
                q["continuation-token"] = token
            _status, body, _ = self._signed_request("GET", "", query=q)
            root = ET.fromstring(body)
            ns = ""
            if root.tag.startswith("{"):
                ns = root.tag.split("}")[0] + "}"
            for node in root.findall(f"{ns}Contents"):
                k_el = node.find(f"{ns}Key")
                sz_el = node.find(f"{ns}Size")
                lm_el = node.find(f"{ns}LastModified")
                if k_el is not None and k_el.text:
                    items.append(
                        {
                            "key": k_el.text,
                            "size": int(sz_el.text) if sz_el is not None and sz_el.text else 0,
                            "last_modified": lm_el.text if lm_el is not None else "",
                        }
                    )
            is_trunc = root.find(f"{ns}IsTruncated")
            next_tok = root.find(f"{ns}NextContinuationToken")
            if is_trunc is not None and (is_trunc.text or "").lower() == "true" and next_tok is not None and next_tok.text:
                token = next_tok.text
            else:
                break
        return items
