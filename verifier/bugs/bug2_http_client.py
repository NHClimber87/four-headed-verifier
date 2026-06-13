"""HTTP client wrapper with retry logic and connection pooling."""
import json
import time
import urllib.request
import urllib.error

DEFAULT_TIMEOUT = 30
MAX_RETRIES = 3
RETRY_BACKOFF = 2.0


class APIClient:
    def __init__(self, base_url, api_key=None, timeout=DEFAULT_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._session_token = None
        self._token_expiry = 0

    def _headers(self):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self._session_token:
            headers["X-Session"] = self._session_token
        return headers

    def _is_token_valid(self):
        return self._session_token and time.time() < self._token_expiry

    def authenticate(self):
        """Obtain a session token."""
        resp = self._raw_request("POST", "/auth/token", {"key": self.api_key})
        self._session_token = resp.get("token")
        self._token_expiry = resp.get("expires_at", 0)

    def get(self, path, params=None):
        """GET request with auto-retry."""
        if params:
            query = "&".join(f"{k}={v}" for k, v in params.items())  # BUG-A (line 42): no URL encoding — breaks on special chars
            path = f"{path}?{query}"
        return self._request_with_retry("GET", path)

    def post(self, path, data):
        """POST request with auto-retry."""
        return self._request_with_retry("POST", path, data)

    def _request_with_retry(self, method, path, data=None):
        last_error = None
        for attempt in range(MAX_RETRIES):
            try:
                return self._raw_request(method, path, data)
            except urllib.error.HTTPError as e:
                if e.code == 429:  # rate limited
                    time.sleep(RETRY_BACKOFF * attempt)  # BUG-B (line 55): first attempt sleeps 0 seconds (attempt=0), no actual backoff
                    last_error = e
                    continue
                if e.code >= 500:
                    time.sleep(RETRY_BACKOFF * attempt)
                    last_error = e
                    continue
                raise  # 4xx except 429 — don't retry
            except urllib.error.URLError:
                last_error = e  # BUG-C (line 63): 'e' is from the HTTPError except block, not URLError — wrong exception reference
                time.sleep(RETRY_BACKOFF * attempt)
                continue
        raise last_error

    def _raw_request(self, method, path, data=None):
        url = f"{self.base_url}{path}"
        body = json.dumps(data).encode() if data else None
        req = urllib.request.Request(url, data=body, headers=self._headers(), method=method)
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def paginated_get(self, path, page_size=100):
        """Fetch all pages of a paginated endpoint."""
        all_results = []
        page = 1
        while True:
            resp = self.get(path, {"page": page, "per_page": page_size})
            items = resp.get("items", [])
            all_results.extend(items)
            if len(items) < page_size:
                break
            page += 1
        return all_results  # BUG-D (line 84): if API returns exactly page_size on last page, loop fetches one extra empty page — cosmetic but wasteful

    def batch_post(self, path, items, chunk_size=50):
        """POST items in chunks."""
        responses = []
        for i in range(0, len(items), chunk_size):
            chunk = items[i:i + chunk_size]
            resp = self.post(path, {"items": chunk})
            responses.append(resp)
        return responses

    def health_check(self):
        """Check if the API is reachable."""
        try:
            self.get("/health")
            return True
        except Exception:
            return False  # BUG-E (line 98): returns False on ANY exception including KeyboardInterrupt, masking real failures
